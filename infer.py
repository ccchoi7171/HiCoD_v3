"""Run hierarchical HiCoD video outpainting."""

import argparse

import yaml

from hicod.memory import MEMORY_REFERENCE_POLICIES
from hicod.schedule import parse_memory_blocks
from inference.pipeline import run
from models.ltx import project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--pipeline", choices=("hierarchical",))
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
    for key in (
        "frames",
        "fps",
        "canvas-width",
        "canvas-height",
        "seed",
        "denoising-steps",
    ):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--observation-position", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--observation-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument(
        "--spatial-blending",
        action=argparse.BooleanOptionalAction,
        help="Blend observed RGB along generated edges after decoding (default: on)",
    )
    parser.add_argument(
        "--max-canvas-tokens",
        type=int,
        help="Maximum spatial tokens per Active latent frame",
    )
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument(
        "--insertion-interval",
        type=int,
        help="Denoising steps between hierarchical insertions",
    )
    parser.add_argument("--oaca-mode", choices=("v_only", "qkv"), help="Require this saved OACA mode")
    parser.add_argument(
        "--memory-reference-policy",
        choices=MEMORY_REFERENCE_POLICIES,
        help="Require this saved Observation Memory reference policy (older checkpoints use midpoint)",
    )
    parser.add_argument(
        "--memory-query-blocks",
        type=parse_memory_blocks,
        help="Require this saved number of observation-reading video blocks",
    )
    parser.add_argument(
        "--disable-oaca",
        action="store_true",
        help="Use the adapted Cooperative weights with OACA disabled",
    )
    parser.add_argument(
        "--original-stage1",
        action="store_true",
        help="Use the Stage 2 checkpoint's original Stage 1 provenance",
    )
    parser.add_argument(
        "--no-oaca-cache",
        action="store_false",
        dest="oaca_cache",
        help="Recompute static observation context for a cache-equivalence check",
    )
    parser.set_defaults(disable_oaca=None, original_stage1=None, oaca_cache=None)
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    args = vars(parser.parse_args())
    config_path = project_path(args.pop("config"))
    config = yaml.safe_load(config_path.read_text())
    spatial_blending = args.pop("spatial_blending")
    if spatial_blending is not None:
        config.setdefault("spatial_blending", {})["enabled"] = spatial_blending
    overrides = set(config["hierarchical"]) if config_path != project_path("configs/inference.yaml") else set()
    for key in ("denoising_steps", "insertion_interval"):
        value = args.pop(key)
        if value is not None:
            config["hierarchical"][key] = value
            overrides.add(key)
    config["hierarchical_overrides"] = sorted(overrides)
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
    if config.get("original_stage1") and checkpoint is None:
        parser.error("--original-stage1 requires a Stage 2 --checkpoint")
    if config.get("original_stage1") and config.get("disable_oaca"):
        parser.error("--original-stage1 cannot be combined with --disable-oaca")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    settings = run(config, input_path=input_path, checkpoint=checkpoint, output_path=output_path)
    print(yaml.safe_dump(settings, sort_keys=False), end="")


if __name__ == "__main__":
    main()
