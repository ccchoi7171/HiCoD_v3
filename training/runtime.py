"""Shared run ownership, ordered prefetch, timing and checkpoint publication."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

from models.ltx import project_path


def timestamp(device: torch.device, profile: bool) -> float:
    if profile and device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def record_event(path: Path | None, /, **values) -> None:
    line = json.dumps(values, allow_nan=False)
    print(line, flush=True)
    if path is not None:
        with path.open("a") as stream:
            stream.write(line + "\n")


def prefetch(draws, load, enabled: bool) -> Iterator:
    """Read at most one extra draw without advancing a sampler or a checkpoint cursor."""
    if not enabled or len(draws) < 2:
        yield from map(load, draws)
        return
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(load, draws[0])
        for draw in draws[1:]:
            current = pending.result()
            pending = reader.submit(load, draw)
            yield current
            del current
        yield pending.result()


def checkpoint_due(previous_samples: int, completed_samples: int, interval: int) -> bool:
    """Return true once when a safe optimizer boundary crosses an interval."""
    return previous_samples // interval < completed_samples // interval


def publish_checkpoint_alias(source: Path, alias: Path) -> None:
    """Replace each file atomically. Resume also checks the pair’s shared run ID."""
    for src, dst in (
        (source, alias),
        (source.with_suffix(".pt"), alias.with_suffix(".pt")),
    ):
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copyfile(src, tmp)
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink()


@contextmanager
def claim_output(output: Path, adapter: str | None, *, stage: str = "stage1") -> Iterator[None]:
    """Exclude concurrent writers, including two resumes of the same run."""
    distributed = dist.is_initialized() or int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed and (stage != "stage1" or not dist.is_initialized() or dist.get_rank() != 0):
        raise ValueError(f"{stage} requires a single output writer")
    if not output.is_relative_to(project_path("outputs")) or output == project_path("outputs"):
        raise ValueError("Choose a dedicated subdirectory of outputs/")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / f".{stage}.lock"
    with lock.open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"{stage} output is already in use: {output}") from exc
        if any(p != lock for p in output.iterdir()) and (not adapter or project_path(adapter).parent != output):
            raise ValueError(f"Use an empty {stage} output directory or resume its matching checkpoint")
        yield
