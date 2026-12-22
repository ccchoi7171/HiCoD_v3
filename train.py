"""Train or verify mixed-noise Stage 1 and OACA Stage 2."""

import argparse
import math

import yaml
from safetensors import safe_open

from hicod.memory import MEMORY_REFERENCE_POLICIES
from hicod.schedule import parse_memory_blocks
from models.ltx import OACA_STAGE2_ARCHITECTURE, project_path, stage2_metadata


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _mrs_weight(value: str) -> float:
    weight = float(value)
    if not math.isfinite(weight) or weight < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative MRS weight")
    return weight


def _resume_spec(value: str) -> dict:
    from training.trainer import checkpoint_mrs_weight

    path = project_path(value)
    if not path.is_file():
        raise FileNotFoundError(path)
    with safe_open(path, framework="pt") as stream:
        metadata = stream.metadata() or {}
        spec = stage2_metadata(metadata)
    if not spec or spec.get("architecture") != OACA_STAGE2_ARCHITECTURE:
        raise ValueError(f"Stage 2 resume requires an OACA checkpoint: {value}")
    return {**spec, "mrs_weight": checkpoint_mrs_weight(metadata)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("stage1", "stage2"), required=True)
    parser.add_argument(
        "--config",
        help="Project-relative YAML. Defaults to the selected stage's configuration",
    )
    parser.add_argument(
        "--resume",
        help="Project-relative .safetensors (training also requires paired .pt)",
    )
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    for key in ("gradient-accumulation-steps", "seed"):
        parser.add_argument("--" + key, type=int)
    joint = parser.add_argument_group("Stage 1 and Stage 2")
    action = joint.add_mutually_exclusive_group()
    action.add_argument(
        "--check-data",
        action="store_true",
        help="Audit files and source splits without a model",
    )
    action.add_argument(
        "--simulate",
        type=int,
        metavar="N",
        help="Simulate N samples on CPU without data or weights",
    )
    action.add_argument(
        "--dry-run",
        action="store_true",
        help="Backward per probe without an optimizer or writes",
    )
    action.add_argument(
        "--validate",
        action="store_true",
        help="Fixed held-out inputs, no optimizer or writes",
    )
    joint.add_argument(
        "--allow-partial",
        action="store_true",
        help="Use complete quartets only during verification",
    )
    joint.add_argument(
        "--sample",
        action="append",
        metavar="SUBSET/ID",
        help="Limit partial verification to named IDs",
    )
    joint.add_argument(
        "--diagnose",
        action="store_true",
        help="Validation only, run one controlled comparison",
    )
    joint.add_argument("--epochs", type=int)
    joint.add_argument(
        "--long-repeats",
        type=_positive_int,
        help="Long draws per original and epoch (Stage 2 accepts 3, 4 or 5)",
    )
    joint.add_argument("--min-learning-rate", type=float)
    joint.add_argument(
        "--save-every-samples",
        type=int,
        help="Cumulative training samples between saves",
    )
    joint.add_argument("--validate-every-epochs", type=int)
    joint.add_argument(
        "--validation-limit",
        type=int,
        help="Maximum fixed originals per subset, 0 uses all",
    )
    joint.add_argument("--short-limit", type=int, help="Limit Short originals for Stage 1 or diagnostic probes")
    joint.add_argument("--long-limit", type=int, help="Maximum Long training originals, 0 uses all")
    joint.add_argument("--output-dir", help="Project-relative run directory")
    joint.add_argument("--render-on-error", choices=("stop", "skip"))
    joint.add_argument(
        "--render-timeout",
        type=_positive_int,
        help="Validation render timeout in seconds",
    )
    joint.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        help="Enable or disable DiT checkpointing",
    )
    stage1 = parser.add_argument_group("Stage 1")
    stage1.add_argument(
        "--inference-steps",
        type=int,
        help="Validation only, run sparse Euler from pure noise",
    )
    for key in ("active-count", "long-min-stride"):
        stage1.add_argument("--" + key, type=int)
    for family in ("lora", "self", "cross", "adaln", "ffn"):
        stage1.add_argument(f"--{family}-rank", type=int)
        stage1.add_argument(f"--{family}-alpha", type=int)
    stage1.add_argument("--lora-dropout", type=float)
    stage2 = parser.add_argument_group("Stage 2")
    stage2.add_argument("--oaca-mode", choices=("v_only", "qkv"))
    stage2.add_argument(
        "--memory-reference-policy",
        choices=MEMORY_REFERENCE_POLICIES,
        help="Observation range for each Active. A resumed checkpoint supplies its saved policy.",
    )
    stage2.add_argument(
        "--mrs-weight", type=_mrs_weight,
        help="Weight of first-read Memory Residual Supervision. Zero trains with masked FM alone.",
    )
    stage2.add_argument(
        "--memory-query-blocks",
        type=parse_memory_blocks,
        metavar="all|N",
        help="Video blocks that read the static observation bank",
    )
    stage2.add_argument(
        "--oaca-ablation",
        action=argparse.BooleanOptionalAction,
        help="Compare matched OACA ON/OFF predictions during validation",
    )
    stage2.add_argument(
        "--disable-oaca",
        action="store_true",
        help="Validate the adapted Cooperative weights with OACA disabled",
    )
    stage2.add_argument(
        "--original-stage1",
        action="store_true",
        help="Validate the Stage 2 checkpoint's original Stage 1 provenance",
    )
    stage2.add_argument(
        "--stage1-adapter",
        help="Initial Stage 1 weights or a verified original comparison file",
    )
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    default_path = project_path(f"configs/{stage}.yaml")
    path = project_path(args.pop("config") or f"configs/{stage}.yaml")
    shipped_config = path == default_path
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("stage") != stage:
        parser.error("Choose the matching --stage and --config together")
    config.setdefault("render_on_error", "stop")
    config.setdefault("render_timeout", 600)
    other_stage = stage2 if stage == "stage1" else stage1
    for option in other_stage._group_actions:
        value = args.pop(option.dest)
        if value is not option.default:
            parser.error(f"{option.option_strings[0]} is for {other_stage.title} only")

    flags = {
        k: args.pop(k)
        for k in (
            "check_data",
            "dry_run",
            "validate",
            "allow_partial",
            "diagnose",
        )
    }
    flags["selected"] = args.pop("sample")
    flags["simulate_count"] = args.pop("simulate")
    minimum = args.pop("min_learning_rate")
    if minimum is not None:
        args["final_learning_rate"] = minimum
    long_repeats = args.pop("long_repeats")
    if long_repeats is not None:
        if stage == "stage1":
            config["long_repeats"] = long_repeats
        else:
            if long_repeats not in (3, 4, 5):
                parser.error("Stage 2 --long-repeats must be 3, 4 or 5")
            config["sampling"]["long_repeats"] = long_repeats
    if stage == "stage1":
        from training.stage1.runner import run as run_stage1

        lora = config["lora"]
        for family in ("lora", "self", "cross", "adaln", "ffn"):
            for quantity in ("rank", "alpha"):
                value = args.pop(f"{family}_{quantity}")
                if value is not None:
                    if family == "cross":
                        lora.pop(f"cross_{quantity}", None)
                        lora[f"text_{quantity}"] = value
                    else:
                        lora[quantity if family == "lora" else f"{family}_{quantity}"] = value
        dropout = args.pop("lora_dropout")
        if dropout is not None:
            lora["dropout"] = dropout
        steps = args.pop("inference_steps")
        if steps is not None and (steps < 1 or not flags["validate"]):
            parser.error("--inference-steps requires --validate and a positive count")
        flags["inference_steps"] = steps or 0
    else:
        from hicod.oaca import OACAConfig

        if not isinstance(config.get("oaca"), dict):
            parser.error("Stage 2 requires an oaca mapping. Use configs/stage2.yaml for V3")
        mode = args.pop("oaca_mode")
        reference_policy = args.pop("memory_reference_policy")
        mrs_weight = args.pop("mrs_weight")
        memory_query_blocks = args.pop("memory_query_blocks")
        ablation = args.pop("oaca_ablation")
        if ablation is not None:
            config["validation"]["oaca_ablation"] = ablation
        flags["disable_oaca"] = args.pop("disable_oaca")
        original_stage1 = args.pop("original_stage1")
        if flags["disable_oaca"] and not flags["validate"]:
            parser.error("--disable-oaca is for validation only")
        if original_stage1 and (
            not flags["validate"] or flags["disable_oaca"] or not (args["resume"] or config.get("resume"))
        ):
            parser.error(
                "--original-stage1 requires Stage 2 --validate --resume and cannot be combined with --disable-oaca"
            )
        if original_stage1:
            flags["original_stage1"] = True
        resume_path = args["resume"] or config.get("resume")
        if resume_path is not None:
            args["resume"] = resume_path
            try:
                spec = _resume_spec(resume_path)
            except (FileNotFoundError, TypeError, ValueError) as error:
                parser.error(str(error))
            if shipped_config and mrs_weight is None:
                mrs_weight = spec.get("mrs_weight", 0.0)
            saved_oaca = spec["oaca"]
            if mode is not None and mode != saved_oaca["mode"]:
                parser.error(f"--oaca-mode {mode} conflicts with checkpoint mode {saved_oaca['mode']}")
            saved_policy = saved_oaca.get("reference_policy", "midpoint")
            if reference_policy is not None and reference_policy != saved_policy:
                parser.error(
                    f"--memory-reference-policy {reference_policy} conflicts with checkpoint policy {saved_policy}"
                )
            if memory_query_blocks is not None and memory_query_blocks != saved_oaca["memory_query_blocks"]:
                parser.error(
                    "--memory-query-blocks conflicts with the checkpoint architecture "
                    f"({saved_oaca['memory_query_blocks']!r})"
                )
            if not shipped_config:
                requested_fields = dict(config["oaca"])
                if mode is not None:
                    requested_fields["mode"] = mode
                if memory_query_blocks is not None:
                    requested_fields["memory_query_blocks"] = memory_query_blocks
                policy = reference_policy or requested_fields.get("reference_policy", saved_policy)
                try:
                    requested = OACAConfig.from_dict(requested_fields, reference_policy=policy)
                except (TypeError, ValueError) as error:
                    parser.error(str(error))
                if requested.reference_policy != saved_policy:
                    parser.error(
                        f"oaca.reference_policy conflicts with {resume_path}. Use its saved policy {saved_policy}"
                    )
                for key in requested_fields.keys() - {"reference_policy"}:
                    if getattr(requested, key) != saved_oaca.get(key):
                        parser.error(f"oaca.{key} conflicts with {resume_path}. Use its saved architecture")
                if config.get("hierarchical", spec["hierarchical"]) != spec["hierarchical"]:
                    parser.error(f"The explicit hierarchical schedule conflicts with {resume_path}")
            config["oaca"] = saved_oaca
            config["hierarchical"] = spec["hierarchical"]
        elif mode is not None:
            config["oaca"]["mode"] = mode
            if shipped_config and mode == "v_only" and mrs_weight is None:
                mrs_weight = 0.0
        if mrs_weight is not None:
            config["loss"]["mrs_weight"] = mrs_weight
        if resume_path is None and memory_query_blocks is not None:
            config["oaca"]["memory_query_blocks"] = memory_query_blocks
        from training.stage2.objective import validate_oaca_loss

        try:
            config["oaca"] = OACAConfig.from_dict(config["oaca"], reference_policy=reference_policy).to_dict()
            validate_oaca_loss(config["loss"])
        except ValueError as error:
            parser.error(str(error))
        resolved_mode = config["oaca"]["mode"]
        automatic_outputs = {
            f"outputs/v3/stage2/{name}{loss}{policy}"
            for name in ("v_only", "qkv")
            for loss in ("", "_mrs")
            for policy in ("", "_next_active")
        }
        if args.get("output_dir") is None and config.get("output_dir") in automatic_outputs:
            suffix = "_mrs" if config["loss"].get("mrs_weight", 0.0) > 0 else ""
            if config["oaca"].get("reference_policy") == "next_active":
                suffix += "_next_active"
            config["output_dir"] = f"outputs/v3/stage2/{resolved_mode}{suffix}"
    config.update({key: value for key, value in args.items() if value is not None})
    if config["render_on_error"] not in ("stop", "skip"):
        parser.error("render_on_error must be stop or skip")
    if type(config["render_timeout"]) is not int or config["render_timeout"] < 1:
        parser.error("render_timeout must be a positive integer")
    if stage == "stage1":
        run_stage1(config, **flags)
    else:
        from training.stage2.runner import run as run_stage2

        run_stage2(config, **flags)


if __name__ == "__main__":
    main()
