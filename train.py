"""Train or verify mixed-noise Stage 1 and OACA Stage 2."""

import argparse

import yaml
from safetensors import safe_open

from hicod.memory import MEMORY_REFERENCE_POLICIES
from hicod.schedule import parse_memory_blocks
from models.ltx import OACA_STAGE2_ARCHITECTURE, project_path, stage2_metadata
from training.input_source import INPUT_SOURCES, check_input_sources
from training.losses.factory import LOSS_MODES, select_loss


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _select_input_sources(cfg: dict, args: dict) -> None:
    """Apply source CLI overrides only to the subsets used by this training stage."""
    data = cfg["data"]
    stage1 = cfg["stage"] == "stage1"
    shared_mode = args.pop("input_source")
    stage2_manifest = args.pop("source_manifest", None)
    for name, subset in (("short", "121f"), ("long", "longvideos")):
        if name == "short" and not stage1:
            continue
        mode = args.pop(f"{name}_input_source") or shared_mode
        path = args.pop(f"{name}_source_manifest")
        if not stage1 and stage2_manifest is not None:
            if path is not None and path != stage2_manifest:
                raise ValueError("--source-manifest and --long-source-manifest must name the same bundle")
            path = stage2_manifest
        if path is not None:
            if mode == "rgb":
                raise ValueError(f"A --{name}-source-manifest requires latent input for {subset}")
            mode = "latent"
            if stage1:
                data.setdefault("source_manifests", {})[subset] = path
            else:
                data["source_manifest"] = path
        if mode is not None:
            data.setdefault("input_source", {})[subset] = mode
    check_input_sources(cfg)


def _resume_spec(value: str, *, training_loss: bool = True, read_sidecar: bool = True) -> dict:
    from training.trainer import checkpoint_loss

    path = project_path(value)
    if not path.is_file():
        raise FileNotFoundError(path)
    with safe_open(path, framework="pt") as stream:
        metadata = stream.metadata() or {}
        spec = stage2_metadata(metadata)
    if not spec or spec.get("architecture") != OACA_STAGE2_ARCHITECTURE:
        raise ValueError(f"Stage 2 resume requires an OACA checkpoint: {value}")
    loss = checkpoint_loss(metadata) if training_loss else None
    if training_loss and read_sidecar and loss is None and path.with_suffix(".pt").is_file():
        # mmap reads the legacy configuration and parameter-group manifest
        # without materializing the 22B run's Adam moments.
        import torch

        snapshot = torch.load(path.with_suffix(".pt"), map_location="cpu", mmap=True, weights_only=True)
        if snapshot.get("run_id") != metadata.get("run_id") or metadata.get("step") != str(snapshot.get("step")):
            raise ValueError("The adapter and optimizer checkpoint are not a matching pair")
        loss = checkpoint_loss(metadata, snapshot)
    return {**spec, "loss": loss}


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
    joint.add_argument(
        "--input-source", choices=INPUT_SOURCES,
        help="Source for all training subsets in this stage. A subset-specific option overrides it.",
    )
    joint.add_argument("--long-input-source", choices=INPUT_SOURCES, help="Observed input for Long videos")
    joint.add_argument("--long-source-manifest", help="Use the Long observed-latent manifest at this path")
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
        help="Long draws per original and epoch (legacy Stage 2 configs accept 3, 4 or 5)",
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
    stage1.add_argument("--short-input-source", choices=INPUT_SOURCES, help="Observed input for 121-frame videos")
    stage1.add_argument("--short-source-manifest", help="Use the Short observed-latent manifest at this path")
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
    stage2.add_argument(
        "--source-manifest",
        help="Stage 2 observation-cache manifest. disjoint_full also accepts an absolute path to a mounted bundle",
    )
    stage2.add_argument(
        "--stop-after-draws", type=_positive_int, metavar="N",
        help="Save and stop Stage 2 training at the first optimizer update reaching N total draws",
    )
    stage2.add_argument("--oaca-mode", choices=("v_only", "qkv"))
    stage2.add_argument("--loss-mode", choices=LOSS_MODES)
    stage2.add_argument(
        "--init-stage2-adapter",
        help="Start a fresh training run from portable Stage 2 weights, with a new optimizer and cursor",
    )
    stage2.add_argument(
        "--memory-reference-policy",
        choices=MEMORY_REFERENCE_POLICIES,
        help="Observation range for each Active. A resumed checkpoint supplies its saved policy.",
    )
    stage2.add_argument(
        "--mrs-weight", type=float,
        help="Weight of first-read Memory Residual Supervision. Zero trains with masked FM alone.",
    )
    stage2.add_argument("--mcd-weight", type=float, help="Fixed MCD coefficient (default 0.005 in fm_mcd)")
    stage2.add_argument("--mcd-tau", type=float, help="Positive MCD correction RMS stabilizer")
    stage2.add_argument("--mcd-residual-scale", type=float, help="Fixed positive MCD residual normalization")
    stage2.add_argument(
        "--diagnose-mcd-gradients", choices=("context_warmup", "joint_finetuning"),
        help="During --dry-run, compare five fixed MCD weights on one input, without updating parameters",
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

    try:
        _select_input_sources(config, args)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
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
            if config["sampling"].get("strategy") in ("paired_full", "disjoint_full"):
                parser.error(
                    "--long-repeats cannot override the fixed six-draw schedule; "
                    "select a legacy explicit YAML to use this option"
                )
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
        stop_after_draws = args.pop("stop_after_draws")
        if stop_after_draws is not None:
            if flags["simulate_count"] is not None or flags["dry_run"] or flags["validate"] or flags["check_data"]:
                parser.error("--stop-after-draws is for optimizer training only")
            config["stop_after_draws"] = stop_after_draws
        elif args["resume"] or config.get("resume"):
            config.pop("stop_after_draws", None)
        mode = args.pop("oaca_mode")
        reference_policy = args.pop("memory_reference_policy")
        loss_mode = args.pop("loss_mode")
        loss_overrides = {
            key: value for key in ("mrs_weight", "mcd_weight", "mcd_tau", "mcd_residual_scale")
            if (value := args.pop(key)) is not None
        }
        diagnosis = args.pop("diagnose_mcd_gradients")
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
        explicit_init = args.pop("init_stage2_adapter")
        if args["resume"] and explicit_init:
            parser.error("--resume and --init-stage2-adapter are mutually exclusive")
        # A saved YAML records how its run originally started. A full resume
        # no longer needs that donor. Conversely, an explicit fresh seed drops
        # any archived resume cursor.
        if args["resume"]:
            config.pop("init_stage2_adapter", None)
        if explicit_init:
            config["resume"] = None
        resume_path = args["resume"] or config.get("resume")
        init_path = explicit_init or config.get("init_stage2_adapter")
        if init_path and (resume_path or flags["validate"]):
            parser.error("--init-stage2-adapter starts a fresh run and conflicts with --resume and --validate")
        if init_path:
            config["init_stage2_adapter"] = init_path
        source = resume_path or init_path
        saved_loss = None
        if source is not None:
            args["resume"] = resume_path
            try:
                spec = _resume_spec(source, training_loss=bool(resume_path), read_sidecar=not flags["validate"])
            except (FileNotFoundError, TypeError, ValueError) as error:
                parser.error(str(error))
            saved_loss = spec["loss"] if resume_path else None
            if resume_path and saved_loss is None and shipped_config and not (loss_mode or loss_overrides):
                if not flags["validate"]:
                    parser.error("Unknown legacy Stage 2 objective; specify its original --loss-mode or training YAML")
                # A portable validation checkpoint needs no training-only objective.
                loss_mode = "fm"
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
                # Archived YAMLs used the explicit midpoint table as a placeholder
                # for the selected policy's default. A resumed run owns that default.
                if (
                    policy == saved_policy == "next_active"
                    and requested_fields.get("spatial_pool") == OACAConfig().spatial_pool
                ):
                    requested_fields["reference_policy"] = policy
                    requested_fields["spatial_pool"] = saved_oaca["spatial_pool"]
                try:
                    requested = OACAConfig.from_dict(requested_fields, reference_policy=policy)
                except (TypeError, ValueError) as error:
                    parser.error(str(error))
                if requested.reference_policy != saved_policy:
                    parser.error(
                        f"oaca.reference_policy conflicts with {source}. Use its saved policy {saved_policy}"
                    )
                for key in requested_fields.keys() - {"reference_policy"}:
                    if getattr(requested, key) != saved_oaca.get(key):
                        parser.error(f"oaca.{key} conflicts with {source}. Use its saved architecture")
                if config.get("hierarchical", spec["hierarchical"]) != spec["hierarchical"]:
                    parser.error(f"The explicit hierarchical schedule conflicts with {source}")
            config["oaca"] = saved_oaca
            config["hierarchical"] = spec["hierarchical"]
        elif mode is not None:
            config["oaca"]["mode"] = mode
        if source is None and memory_query_blocks is not None:
            config["oaca"]["memory_query_blocks"] = memory_query_blocks
        try:
            config["oaca"] = OACAConfig.from_dict(config["oaca"], reference_policy=reference_policy).to_dict()
            loss_config = saved_loss.to_config() if shipped_config and saved_loss is not None else config["loss"]
            loss = select_loss(
                loss_config, loss_mode, loss_overrides, legacy_cli=shipped_config or "mode" not in loss_config
            )
            if resume_path and saved_loss is None and loss.mode == "fm_mcd" and not flags["validate"]:
                raise ValueError("Cannot resume an unversioned checkpoint with MCD. Use --init-stage2-adapter instead")
            if saved_loss is not None and loss != saved_loss and not flags["validate"]:
                raise ValueError(
                    "Stage 2 resume requires its saved loss configuration. Use --init-stage2-adapter for a new objective"
                )
            config["loss"] = loss.to_config()
        except ValueError as error:
            parser.error(str(error))
        if diagnosis:
            if not flags["dry_run"] or not loss.uses_mcd:
                parser.error("--diagnose-mcd-gradients requires --dry-run and a positive-weight fm_mcd objective")
            flags["diagnose_mcd_gradients"] = diagnosis
        resolved_mode = config["oaca"]["mode"]
        automatic_outputs = {
            f"outputs/v3/stage2/{name}{loss}{policy}"
            for name in ("v_only", "qkv")
            for loss in ("", "_mrs", "_mcd")
            for policy in ("", "_next_active")
        }
        if args.get("output_dir") is None and config.get("output_dir") in automatic_outputs:
            suffix = {"fm": "", "fm_mrs": "_mrs", "fm_mcd": "_mcd"}[loss.mode]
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
