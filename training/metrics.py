"""Training provenance and opt-in measurements for the single-device experiment."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import yaml

from models.ltx import OACA_STAGE2_ARCHITECTURE


def save_config(output: Path, cfg: dict) -> None:
    """Keep the original invocation as well as the latest resolved config on resume."""
    path = output / "config.yaml"
    if path.exists():
        path = output / "config.resume.yaml"
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    tmp.replace(path)
    print(
        json.dumps({"event": "resolved_config", "config": cfg}, allow_nan=False),
        flush=True,
    )


def _stage2(model) -> bool:
    spec = getattr(model, "stage2_spec", None)
    return isinstance(spec, dict) and spec.get("architecture") == OACA_STAGE2_ARCHITECTURE


def _probes(model) -> dict[str, torch.Tensor]:
    """Select bounded representative tensors without copying every large adapter."""
    probes: dict[str, torch.Tensor] = {}
    selected: set[str] = set()
    stage2 = _stage2(model)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = _probe_group(name, stage2=stage2)
        if group == "context" and ".context." in name and name.endswith(".B.weight"):
            target = name.split(".context.", 1)[1].removesuffix(".B.weight")
            key = f"context/{target}"
            if key not in selected:
                probes[name] = parameter
                selected.add(key)
        elif group == "gate" and "gate" not in selected:
            probes[name] = parameter
            selected.add("gate")
        elif group == "score" and name.endswith(".key.weight") and "score" not in selected:
            probes[name] = parameter
            selected.add("score")
        elif ".lora_B." in name:
            for suffix in (
                "attn1.to_q",
                "attn2.to_q",
                "adaln_single.linear",
                "ff.net.0.proj",
                "ff.net.2",
            ):
                if f"{suffix}.lora_B." in name:
                    key = f"{group}/{suffix}"
                    if key not in selected:
                        probes[name] = parameter
                        selected.add(key)
    return probes


def _probe_group(name: str, *, stage2: bool = False) -> str:
    if "hicod_oaca." in name:
        if ".context." in name:
            return "context"
        if name.endswith(".gate"):
            return "gate"
        if name.endswith((".query.weight", ".key.weight")):
            return "score"
    return "cooperative" if stage2 else "lora"


@contextmanager
def update_metrics(optimizer, model, enabled: bool) -> Iterator[dict]:
    """Time only the optimizer and sample parameter deltas after the activation peak."""
    result: dict = {}
    if optimizer is None or not enabled:
        yield result
        return
    device = model.device
    cuda = device.type == "cuda"
    stage2 = _stage2(model)
    probes = _probes(model)
    before: dict[str, torch.Tensor] = {}
    started = 0.0

    def timestamp() -> float:
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def pre_step(_opt, _args, _kwargs):
        nonlocal started
        for name, param in probes.items():
            if param.grad is not None:
                before[name] = param.detach().clone()
        started = timestamp()

    def post_step(opt, _args, _kwargs):
        result["optimizer_s"] = timestamp() - started
        result["optimizer_state_gib"] = (
            sum(t.nbytes for state in opt.state.values() for t in state.values() if torch.is_tensor(t)) / 2**30
        )
        if cuda:
            result.update(
                post_update_allocated_gib=torch.cuda.memory_allocated(device) / 2**30,
                peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
            )
        deltas = {key: (probes[key].detach() - old).norm().item() for key, old in before.items()}
        if any(not math.isfinite(x) for x in deltas.values()):
            raise FloatingPointError("Non-finite optimizer update")
        result["parameter_delta_norms"] = deltas
        result["parameter_delta_groups"] = {
            name: {
                "probes": len(values),
                "changed": sum(value > 0 for value in values),
                "norm": math.sqrt(math.fsum(value * value for value in values)),
            }
            for name in (("cooperative", "context", "gate", "score") if stage2 else ("lora",))
            if (values := [value for key, value in deltas.items() if _probe_group(key, stage2=stage2) == name])
        }

    pre = optimizer.register_step_pre_hook(pre_step)
    post = optimizer.register_step_post_hook(post_step)
    try:
        yield result
    finally:
        pre.remove()
        post.remove()
