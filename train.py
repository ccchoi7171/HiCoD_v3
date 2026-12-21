"""Train the LTX baseline, Stage 1, or Stage 2 OACA."""

import argparse

import yaml
from safetensors import safe_open

from models.ltx import project_path, stage2_metadata


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _resume_spec(value: str) -> dict:
    path = project_path(value)
    if not path.is_file():
        raise FileNotFoundError(path)
    with safe_open(path, framework="pt") as stream:
        spec = stage2_metadata(stream.metadata() or {})
    if not spec or spec.get("architecture") != "hicod_oaca":
        raise ValueError(f"Stage 2 resume requires an OACA checkpoint: {value}")
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("baseline", "stage1", "stage2"), default="baseline")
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
    baseline = parser.add_argument_group("baseline")
    baseline.add_argument("--save-every", type=int, help="Optimizer steps between baseline saves")
    for key in ("checkpoint", "log", "validation-root"):
        baseline.add_argument("--" + key)
    baseline.add_argument("--dataset", choices=("121f", "longvideos"))
    for key in ("long-window", "steps", "validate-every"):
        baseline.add_argument("--" + key, type=int)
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
        "--staging",
        action="store_true",
        help="Read-only staging data, requires --allow-partial",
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
    joint.add_argument("--short-limit", type=int, help="Maximum Short training originals, 0 uses all")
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
    for key in ("active-count", "long-repeats", "long-min-stride"):
        stage1.add_argument("--" + key, type=int)
    for family in ("lora", "self", "cross", "adaln", "ffn"):
        stage1.add_argument(f"--{family}-rank", type=int)
        stage1.add_argument(f"--{family}-alpha", type=int)
    stage1.add_argument("--lora-dropout", type=float)
    stage2 = parser.add_argument_group("Stage 2")
    stage2.add_argument("--oaca-mode", choices=("v_only", "qkv"))
    stage2.add_argument(
        "--oaca-ablation",
        action=argparse.BooleanOptionalAction,
        help="Compare matched OACA ON/OFF predictions during validation",
    )
    stage2.add_argument(
        "--disable-oaca",
        action="store_true",
        help="Bypass OACA during validation diagnostics",
    )
    stage2.add_argument(
        "--stage1-adapter",
        help="Stage 1 adapter, including a relocated resume dependency",
    )
    stage2.add_argument("--short-per-long", type=float)
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    default = "train" if stage == "baseline" else stage
    path = args.pop("config") or f"configs/{default}.yaml"
    shipped_config = project_path(path) == project_path(f"configs/{default}.yaml")
    config = yaml.safe_load(project_path(path).read_text())
    if not isinstance(config, dict) or config.get("stage", "baseline") != stage:
        parser.error("Choose the matching --stage and --config together")
    if stage in ("stage1", "stage2"):
        config.setdefault("render_on_error", "stop")
        config.setdefault("render_timeout", 600)
    for group, allowed in (
        (baseline, {"baseline"}),
        (stage1, {"stage1"}),
        (stage2, {"stage2"}),
        (joint, {"stage1", "stage2"}),
    ):
        if stage in allowed:
            continue
        for option in group._group_actions:
            value = args.pop(option.dest)
            if value is not option.default:
                parser.error(f"{option.option_strings[0]} is for {group.title} only")
    if stage == "baseline":
        from training.trainer import train

        config.update({key: value for key, value in args.items() if value is not None})
        train(config)
        return

    flags = {
        k: args.pop(k)
        for k in (
            "check_data",
            "dry_run",
            "validate",
            "staging",
            "allow_partial",
            "diagnose",
        )
    }
    flags["selected"] = args.pop("sample")
    flags["simulate_count"] = args.pop("simulate")
    minimum = args.pop("min_learning_rate")
    if minimum is not None:
        args["final_learning_rate"] = minimum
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
        ablation = args.pop("oaca_ablation")
        if ablation is not None:
            config["validation"]["oaca_ablation"] = ablation
        flags["disable_oaca"] = args.pop("disable_oaca")
        if flags["disable_oaca"] and not flags["validate"]:
            parser.error("--disable-oaca is for validation only")
        ratio = args.pop("short_per_long")
        if ratio is not None:
            config["sampling"]["short_per_long"] = ratio
        resume_path = args["resume"] or config.get("resume")
        if resume_path is not None:
            args["resume"] = resume_path
            try:
                spec = _resume_spec(resume_path)
            except (FileNotFoundError, TypeError, ValueError) as error:
                parser.error(str(error))
            saved_oaca = spec["oaca"]
            if mode is not None and mode != saved_oaca["mode"]:
                parser.error(f"--oaca-mode {mode} conflicts with checkpoint mode {saved_oaca['mode']}")
            if not shipped_config:
                for key, value in config["oaca"].items():
                    if key not in saved_oaca or value != saved_oaca[key]:
                        parser.error(f"oaca.{key} conflicts with {resume_path}. Use its saved architecture")
                if config.get("hierarchical", spec["hierarchical"]) != spec["hierarchical"]:
                    parser.error(f"The explicit hierarchical schedule conflicts with {resume_path}")
            config["oaca"] = saved_oaca
            config["hierarchical"] = spec["hierarchical"]
        elif mode is not None:
            config["oaca"]["mode"] = mode
        try:
            config["oaca"] = OACAConfig.from_dict(config["oaca"]).to_dict()
        except ValueError as error:
            parser.error(str(error))
        resolved_mode = config["oaca"]["mode"]
        automatic_outputs = {"outputs/v3/stage2/v_only", "outputs/v3/stage2/qkv"}
        if args.get("output_dir") is None and (shipped_config or config.get("output_dir") in automatic_outputs):
            config["output_dir"] = f"outputs/v3/stage2/{resolved_mode}"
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
