"""Stream full-resolution RGB frames around a bounded inference canvas."""

from __future__ import annotations

from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import av
import torch
from av.video.reformatter import Interpolation

from inference.spatial import (
    DEFAULT_CANVAS_TOKENS,
    BoundaryBlend,
    Size,
    SpatialBlendingConfig,
    SpatialPlan,
    plan_spatial,
    restore_frame,
)

_DEFAULT_BLENDING = SpatialBlendingConfig()


def _rgb(frame: av.VideoFrame, size: Size) -> torch.Tensor:
    h, w = size
    pixels = frame.to_ndarray(height=h, width=w, format="rgb24", interpolation=Interpolation.LANCZOS)
    return torch.from_numpy(pixels).permute(2, 0, 1)


def read_observation(path: Path, config: dict, scale: Size) -> tuple[torch.Tensor, float, Size, SpatialPlan]:
    """Keep only working-resolution uint8 observations in memory."""
    requested = config.get("frames")
    if requested is not None and (type(requested) is not int or requested < 1):
        raise ValueError("frames must be positive or null")
    canvas = (config["canvas_height"], config["canvas_width"])
    if any(type(n) is not int or n < 1 for n in canvas):
        raise ValueError("canvas_height and canvas_width must be positive integers")
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("The input file has no video stream")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.base_rate or 24)
        source = (stream.height, stream.width)
        if min(source) < 1:
            raise ValueError("The input stream has no usable video resolution")
        size = config.get("observation_size")
        if size is None:
            factor = min(1.0, canvas[0] / source[0], canvas[1] / source[1])
            size = [max(1, round(n * factor)) for n in source]
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError("observation_size must be [height, width] or null")
        plan = plan_spatial(
            canvas=canvas,
            observation=(size[0], size[1]),
            position=config.get("observation_position"),
            direction=config["outpaint_direction"],
            max_canvas_tokens=config.get("max_canvas_tokens", DEFAULT_CANVAS_TOKENS),
            scale=scale,
        )
        frames = [_rgb(frame, plan.working_observation) for frame in islice(container.decode(video=0), requested)]
    if not frames or (requested is not None and len(frames) < requested):
        raise ValueError(f"Input has {len(frames)} frames, expected {requested or 'at least one'}")
    return torch.stack(frames), fps, source, plan


def write_result(
    frames: torch.Tensor,
    plan: SpatialPlan,
    *,
    input_path: Path,
    output_path: Path,
    fps: int,
    observations: torch.Tensor | None,
    spatial_blending: SpatialBlendingConfig = _DEFAULT_BLENDING,
) -> None:
    """Restore and encode one frame at a time. Only re-read RGB when the original detail is needed."""
    h, w = plan.canvas
    blend = BoundaryBlend.for_plan(plan, spatial_blending) if observations is not None else None
    with ExitStack() as stack:
        originals = None
        if observations is not None and plan.observation != plan.working_observation:
            source = stack.enter_context(av.open(str(input_path)))
            originals = source.decode(video=0)
        output = stack.enter_context(av.open(str(output_path), mode="w"))
        stream = output.add_stream("libx264", rate=fps)
        stream.width, stream.height = w, h
        stream.pix_fmt = "yuv444p" if h % 2 or w % 2 else "yuv420p"
        stream.options = {"crf": "18"}
        for i, frame in enumerate(frames):
            crop = None
            if originals is not None:
                original = next(originals, None)
                if original is None:
                    raise ValueError("Input ended early while restoring observed RGB")
                crop = _rgb(original, plan.observation)
            elif observations is not None:
                crop = observations[i]
            restored = restore_frame(frame, plan, None if crop is None else crop.float().div_(255), blend=blend)
            pixels = restored.mul(255).round_().clamp_(0, 255).byte().permute(1, 2, 0).contiguous().numpy()
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
