"""Run baseline or hierarchical HiCoD video outpainting."""

import argparse

import yaml

from inference.pipeline import run
from models.ltx import project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--pipeline", choices=("baseline", "hierarchical"))
    for key in (
        "input",
        "checkpoint",
        "stage1-adapter",
        "output",
        "prompt",
        "negative-prompt",
        "device",
        "outpaint-direction",
    ):
        parser.add_argument("--" + key)
    for key in ("frames", "fps", "canvas-width", "canvas-height", "seed", "denoising-steps"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--observation-position", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--observation-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--insertion-interval", type=int, help="Denoising steps between hierarchical insertions")
    parser.add_argument(
        "--waiting-step", type=int, dest="waiting_override", help="Pause after this many local latent updates"
    )
    parser.add_argument("--oaca-mode", choices=("v_only", "qkv"), help="Require this saved OACA mode")
    parser.add_argument("--disable-oaca", action="store_true", help="Validation ablation using native Stage 1 attention")
    parser.add_argument(
        "--no-oaca-cache",
        action="store_false",
        dest="oaca_cache",
        help="Recompute static observation context for a cache-equivalence check",
    )
    parser.set_defaults(disable_oaca=None, oaca_cache=None)
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    args = vars(parser.parse_args())
    config = yaml.safe_load(project_path(args.pop("config")).read_text())
    if (args["pipeline"] or config.get("pipeline")) == "hierarchical":
        for key in ("denoising_steps", "insertion_interval"):
            if args[key] is not None:
                config["hierarchical"][key] = args.pop(key)
    elif any(
        args[key] is not None
        for key in ("insertion_interval", "waiting_override", "oaca_mode", "disable_oaca", "oaca_cache")
    ):
        parser.error("Insertion, waiting and OACA controls require hierarchical inference")
    config.update({key: value for key, value in args.items() if value is not None})
    if not config.get("input"):
        parser.error("Set input in the config or pass --input with a project-relative video path")
    input_path = project_path(config["input"])
    checkpoint_value = config.get("checkpoint")
    checkpoint = None if checkpoint_value is None else project_path(checkpoint_value)
    output_path = project_path(config["output"])
    if output_path.suffix.lower() != ".mp4" or output_path == input_path:
        raise ValueError("Choose an MP4 output path distinct from the input")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    settings = run(config, input_path=input_path, checkpoint=checkpoint, output_path=output_path)
    print(yaml.safe_dump(settings, sort_keys=False), end="")


if __name__ == "__main__":
    main()
