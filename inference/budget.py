"""Count hierarchical OACA token membership and attention pairs."""

from __future__ import annotations

import argparse
import json

import torch
import yaml
from ltx_core.types import VIDEO_SCALE_FACTORS

from hicod.memory import select_memory
from hicod.schedule import V2Schedule, active_ids, initial_depth, window_ranges
from inference.hierarchical import JointConfig
from models.ltx import align_frames, project_path


def token_budget(
    config: JointConfig,
    *,
    frames: int = 2880,
    canvas: tuple[int, int] = (1024, 576),
    observation: tuple[int, int] = (576, 576),
    prompts: int = 2,
) -> dict:
    """Count one head of one block. Width precedes height in the public interface."""
    if config.schedule_version != "v2":
        raise ValueError("The OACA budget describes the equal-cycle schedule")
    if frames < 1 or prompts not in (1, 2):
        raise ValueError("Provide a positive RGB length and one or two prompts")
    scale = VIDEO_SCALE_FACTORS
    for full, crop, unit in zip(canvas, observation, (scale.width, scale.height), strict=True):
        if not 0 < crop <= full or crop % unit or (full - crop) % (2 * unit):
            raise ValueError("The centered observation and canvas must align to the VAE grid")
    w, h = canvas[0] // scale.width, canvas[1] // scale.height
    ow, oh = observation[0] // scale.width, observation[1] // scale.height
    padded, _ = align_frames(torch.empty(frames, 1, 1, 1), scale.time, "pad")
    n = 1 + (len(padded) - 1) // scale.time
    first = initial_depth(n, config.max_active_frames)
    schedule = V2Schedule(config.denoising_steps, config.insertion_interval, config.waiting_step)
    rows = []
    for depth in range(first, -1, -1):
        ids = active_ids(n, depth)
        start, stop = schedule.depth_bounds(first, depth)
        steps = sum(schedule.sigmas(t, ids, first) != schedule.sigmas(t + 1, ids, first) for t in range(start, stop))
        if not steps:
            continue
        windows = []
        for left, right in window_ranges(len(ids), config.window_size, config.window_overlap):
            owners = ids[left:right]
            reference_map = select_memory(ids, owners, num_frames=n)
            refs = [len(reference_map[owner]) for owner in owners]
            context = [(value + 1) * ow * oh if value else 0 for value in refs]
            active = len(owners) * w * h
            windows.append(
                {
                    "start": left,
                    "stop": right,
                    "active": active,
                    "context_frames": sum(value + 1 for value in refs if value),
                    "references": sum(refs),
                    "max_references_per_active": max(refs),
                    "context_tokens": sum(context),
                    "joint_pairs": active**2,
                    "readout_pairs": w * h * sum(context),
                    "pairs": active**2 + w * h * sum(context),
                }
            )
        rows.append(
            {
                "depth": depth,
                "stride": 1 << depth,
                "active_frames": len(ids),
                "active_tokens": len(ids) * w * h,
                "references": sum(win["references"] for win in windows),
                "context_tokens": sum(win["context_tokens"] for win in windows),
                "steps": steps,
                "windows": len(windows),
                "peak_window": max(windows, key=lambda v: v["pairs"]),
                "forwards": prompts * steps * len(windows),
                "pairs": prompts * steps * sum(win["pairs"] for win in windows),
            }
        )
    return {
        "frames": frames,
        "padded_frames": len(padded),
        "latents": n,
        "canvas_tokens": w * h,
        "observation_tokens": ow * oh,
        "prompts": prompts,
        "depths": rows,
        "forwards": sum(row["forwards"] for row in rows),
        "pairs_per_head_per_block": sum(row["pairs"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=2880)
    parser.add_argument("--canvas", nargs=2, type=int, default=(1024, 576), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--observation", nargs=2, type=int, default=(576, 576), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--prompts", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    config = JointConfig(**yaml.safe_load(project_path(args.config).read_text())["hierarchical"])
    print(
        json.dumps(
            token_budget(
                config,
                frames=args.frames,
                canvas=tuple(args.canvas),
                observation=tuple(args.observation),
                prompts=args.prompts,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
