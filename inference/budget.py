"""Count hierarchical token membership and attention pairs for either stage."""

from __future__ import annotations

import argparse
import json

import torch
import yaml
from ltx_core.types import VIDEO_SCALE_FACTORS

from hicod.context import packed_count
from hicod.memory import (
    MEMORY_REFERENCE_POLICIES,
    available_observation_frames,
    select_memory,
)
from hicod.oaca import OACAConfig
from hicod.schedule import (
    JointConfig,
    active_ids,
    initial_depth,
    parse_memory_blocks,
    window_ranges,
)
from inference.spatial import DEFAULT_CANVAS_TOKENS, plan_spatial
from models.ltx import LTX_25_VIDEO_BLOCKS, align_frames, project_path


def token_budget(
    config: JointConfig,
    *,
    frames: int = 2880,
    frame_alignment: str = "pad",
    canvas: tuple[int, int] = (1024, 576),
    observation: tuple[int, int] = (576, 576),
    prompts: int = 2,
    max_canvas_tokens: int = DEFAULT_CANVAS_TOKENS,
    direction: str = "center",
    position: list[int] | None = None,
    oaca: dict | OACAConfig | None = None,
    video_blocks: int = LTX_25_VIDEO_BLOCKS,
) -> dict:
    """Count one head of one block. Width precedes height in the public interface."""
    if frames < 1 or prompts not in (1, 2):
        raise ValueError("Provide a positive RGB length and one or two prompts")
    if type(video_blocks) is not int or video_blocks < 1:
        raise ValueError("video_blocks must be a positive integer")
    oaca_config = None if oaca is None else (oaca if isinstance(oaca, OACAConfig) else OACAConfig.from_dict(oaca))
    memory_blocks = 0 if oaca_config is None else oaca_config.resolve(video_blocks)
    scale = VIDEO_SCALE_FACTORS
    plan = plan_spatial(
        canvas=(canvas[1], canvas[0]),
        observation=(observation[1], observation[0]),
        position=position,
        direction=direction,
        max_canvas_tokens=max_canvas_tokens,
    )
    h, w = plan.grid
    y1, x1, y2, x2 = plan.box
    oh, ow = y2 - y1, x2 - x1
    aligned, _ = align_frames(torch.empty(frames, 1, 1, 1), scale.time, frame_alignment)
    n = 1 + (len(aligned) - 1) // scale.time
    observed_frames = available_observation_frames(frames, scale.time)
    first = initial_depth(n, config.max_active_frames)
    schedule = config.schedule()
    rows = []
    for depth in range(first, -1, -1):
        ids = active_ids(n, depth)
        start, stop = schedule.depth_bounds(first, depth)
        steps = stop - start
        if not steps:
            continue
        windows = []
        for left, right in window_ranges(len(ids), config.window_size, config.window_overlap):
            owners = ids[left:right]
            if oaca_config is None:
                refs = [0] * len(owners)
                memory_tokens = [0] * len(owners)
            else:
                reference_map = select_memory(
                    ids,
                    owners,
                    num_frames=n,
                    policy=oaca_config.reference_policy,
                    active_gap=1 << depth,
                    observed_frames=observed_frames,
                )
                refs = [len(reference_map[owner]) for owner in owners]
                memory_tokens = [
                    packed_count(
                        plan.box,
                        owner,
                        tuple(sorted((owner, *reference_map[owner]))),
                        oaca_config.spatial_pool,
                    )
                    if reference_map[owner]
                    else 0
                    for owner in owners
                ]
            active = len(owners) * w * h
            eligible = sum(bool(value) for value in refs)
            r_tokens = eligible * w * h
            local_memory = sum(w * h * (w * h + tokens) for tokens in memory_tokens if tokens)
            local_propagation = eligible * (w * h) ** 2
            joint = active**2
            qkv_score = joint if eligible and oaca_config is not None and oaca_config.mode == "qkv" else 0
            windows.append(
                {
                    "start": left,
                    "stop": right,
                    "active": active,
                    "context_frames": sum(value + 1 for value in refs if value),
                    "references": sum(refs),
                    "max_references_per_active": max(refs),
                    "memory_tokens": sum(memory_tokens),
                    "eligible_owners": eligible,
                    "joint_pairs_per_block": joint,
                    "joint_pairs_all_blocks": video_blocks * joint,
                    "local_memory_pairs": memory_blocks * local_memory,
                    "local_propagation_pairs": (video_blocks - memory_blocks) * local_propagation,
                    "qkv_score_pairs": video_blocks * qkv_score,
                    "r_tokens_all_blocks": video_blocks * r_tokens,
                    "m_projection_tokens": memory_blocks * sum(memory_tokens),
                    "pairs": video_blocks * (joint + qkv_score)
                    + memory_blocks * local_memory
                    + (video_blocks - memory_blocks) * local_propagation,
                }
            )
        rows.append(
            {
                "depth": depth,
                "stride": 1 << depth,
                "active_frames": len(ids),
                "active_tokens": len(ids) * w * h,
                "references": sum(win["references"] for win in windows),
                "memory_tokens": sum(win["memory_tokens"] for win in windows),
                "steps": steps,
                "windows": len(windows),
                "peak_window": max(windows, key=lambda v: v["pairs"]),
                "forwards": prompts * steps * len(windows),
                "pairs_all_blocks": prompts * steps * sum(win["pairs"] for win in windows),
            }
        )
    return {
        "frames": frames,
        "padded_frames": len(aligned),
        "latents": n,
        "complete_observation_latents": observed_frames,
        "working_canvas_size": list(plan.working_canvas),
        "working_observation_size": list(plan.working_observation),
        "latent_box_yxyx": list(plan.box),
        "canvas_tokens": w * h,
        "observation_tokens": ow * oh,
        "prompts": prompts,
        "video_blocks": video_blocks,
        "memory_query_blocks": memory_blocks,
        "oaca_mode": None if oaca_config is None else oaca_config.mode,
        "memory_reference_policy": None if oaca_config is None else oaca_config.reference_policy,
        "depths": rows,
        "forwards": sum(row["forwards"] for row in rows),
        "attention_pairs_per_head_all_blocks": sum(row["pairs_all_blocks"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=2880)
    parser.add_argument("--canvas", nargs=2, type=int, default=(1024, 576), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument(
        "--observation",
        nargs=2,
        type=int,
        default=(576, 576),
        metavar=("WIDTH", "HEIGHT"),
    )
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--stage", choices=("stage1", "stage2"), default="stage2")
    parser.add_argument("--max-canvas-tokens", type=int)
    parser.add_argument("--observation-position", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--outpaint-direction")
    parser.add_argument("--prompts", type=int, choices=(1, 2), default=2)
    parser.add_argument("--video-blocks", type=int, default=LTX_25_VIDEO_BLOCKS)
    parser.add_argument("--stage2-config", help="Use the OACA architecture from a Stage 2 YAML. Defaults to V-only.")
    parser.add_argument("--oaca-mode", choices=("v_only", "qkv"))
    parser.add_argument("--memory-reference-policy", choices=MEMORY_REFERENCE_POLICIES)
    parser.add_argument("--memory-query-blocks", type=parse_memory_blocks)
    args = parser.parse_args()
    settings = yaml.safe_load(project_path(args.config).read_text())
    config = JointConfig(**settings["hierarchical"])
    oaca = None
    if args.stage == "stage1":
        if any(value is not None for value in (args.oaca_mode, args.memory_query_blocks, args.memory_reference_policy)):
            parser.error("OACA settings require --stage stage2")
        config = config.for_stage1()
    else:
        # With no explicit training config, OACAConfig supplies the historical V-only budget.
        base_oaca = (
            {} if args.stage2_config is None else yaml.safe_load(project_path(args.stage2_config).read_text())["oaca"]
        )
        oaca = OACAConfig.from_dict(
            {
                **base_oaca,
                **({"mode": args.oaca_mode} if args.oaca_mode is not None else {}),
                **({"memory_query_blocks": args.memory_query_blocks} if args.memory_query_blocks is not None else {}),
            },
            reference_policy=args.memory_reference_policy,
        )
    budget = (
        args.max_canvas_tokens
        if args.max_canvas_tokens is not None
        else settings.get("max_canvas_tokens", DEFAULT_CANVAS_TOKENS)
    )
    print(
        json.dumps(
            token_budget(
                config,
                frames=args.frames,
                frame_alignment=settings.get("frame_alignment", "pad"),
                canvas=tuple(args.canvas),
                observation=tuple(args.observation),
                prompts=args.prompts,
                max_canvas_tokens=budget,
                direction=args.outpaint_direction or settings.get("outpaint_direction", "center"),
                position=args.observation_position or settings.get("observation_position"),
                oaca=oaca,
                video_blocks=args.video_blocks,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
