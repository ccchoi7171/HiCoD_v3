"""Two-phase Stage 2 optimization over sparse OACA execution paths."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import torch
import torch.distributed as dist
from torch import nn

from training.losses.mrs import install_mrs_projection  # noqa: F401

PHASE_CONTEXT = "context_warmup"
PHASE_JOINT = "joint_finetuning"


def phase_for_update(completed_updates: int, warmup_updates: int) -> str:
    """Select 2A or 2B from successful optimizer updates only."""
    if type(completed_updates) is not int or completed_updates < 0:
        raise ValueError("completed_updates must be a nonnegative integer")
    if type(warmup_updates) is not int or warmup_updates < 0:
        raise ValueError("context_warmup_updates must be a nonnegative integer")
    return PHASE_CONTEXT if completed_updates < warmup_updates else PHASE_JOINT


def _unique(
    groups: Mapping[str, Iterable[nn.Parameter]],
) -> dict[str, list[nn.Parameter]]:
    result = {name: list(parameters) for name, parameters in groups.items()}
    allowed = {"cooperative", "context", "gate", "score", "mrs"}
    if set(result) - allowed or not {"cooperative", "context", "gate"} <= set(result):
        raise ValueError("Expected cooperative, context and gate parameter groups with optional score and MRS")
    identifiers = [id(parameter) for parameters in result.values() for parameter in parameters]
    if any(not isinstance(parameter, nn.Parameter) for parameters in result.values() for parameter in parameters):
        raise TypeError("Optimizer groups must contain parameters")
    if any(not parameters for parameters in result.values()) or len(identifiers) != len(set(identifiers)):
        raise ValueError("Stage 2 optimizer groups must be nonempty and disjoint")
    return result


def configure_phase(groups: Mapping[str, Iterable[nn.Parameter]], phase: str) -> None:
    """Change only Cooperative trainability at an update boundary."""
    if phase not in (PHASE_CONTEXT, PHASE_JOINT):
        raise ValueError(f"Unknown Stage 2 phase {phase!r}")
    normalized = _unique(groups)
    for name, parameters in normalized.items():
        enabled = name != "cooperative" or phase == PHASE_JOINT
        for parameter in parameters:
            parameter.requires_grad_(enabled)
            if not enabled:
                parameter.grad = None


def mcd_parameters(groups: Mapping[str, Iterable[nn.Parameter]]) -> tuple[nn.Parameter, ...]:
    """Leaves supervised by the directional objective, in native optimizer order."""
    return tuple(
        parameter
        for role, parameters in groups.items()
        if role in ("context", "gate", "score")
        for parameter in parameters
        if parameter.requires_grad
    )


def backward_stage2(result, groups, *, phase: str, mcd_weight: float) -> None:
    """Accumulate this draw, before any synchronization, normalization or clipping."""
    if phase == PHASE_JOINT and mcd_weight and result.mcd is not None:
        # Traverse the shared Full graph for OACA leaves only. Cooperative
        # operations stay differentiable on paths leading to earlier OACA blocks.
        torch.autograd.backward(
            result.mcd,
            grad_tensors=result.mcd.new_tensor(mcd_weight),
            inputs=mcd_parameters(groups),
            retain_graph=True,
        )
        result.fm.backward()
    else:
        # In 2A Cooperative is already frozen. Without an auxiliary this is
        # the original FM/MRS backward, including the exact FM-only fast path.
        result.total.backward()


def build_optimizer(groups, cfg: dict, *, total_updates: int):
    """Build role-specific AdamW groups and an update-count linear schedule."""
    normalized = _unique(groups)
    if type(total_updates) is not int or total_updates < 1:
        raise ValueError("Stage 2 requires at least one planned update")
    base_lr = float(cfg["learning_rate"])
    final_lr = cfg.get("final_learning_rate")
    final_lr = base_lr if final_lr is None else float(final_lr)
    if not 0 < final_lr <= base_lr:
        raise ValueError("final_learning_rate must lie in (0, learning_rate]")
    coop_scale = float(cfg["cooperative_lora"]["lr_scale"])
    gate_lr = float(cfg["value_gate_learning_rate"])
    if not 0 < coop_scale <= 1 or gate_lr <= 0:
        raise ValueError("Invalid Cooperative or value-gate learning rate")
    optimizer_groups = []
    for name, parameters in normalized.items():
        lr = base_lr * coop_scale if name == "cooperative" else gate_lr if name == "gate" else base_lr
        optimizer_groups.append(
            {
                "name": name,
                "params": parameters,
                "lr": lr,
                "initial_lr": lr,
                "weight_decay": 0.0 if name == "gate" else float(cfg["weight_decay"]),
            }
        )
    optimizer = torch.optim.AdamW(optimizer_groups, foreach=False)
    ratio = final_lr / base_lr

    def factor(completed: int) -> float:
        return 1.0 + (ratio - 1.0) * min(completed, total_updates) / total_updates

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [factor] * len(optimizer_groups))
    return optimizer, scheduler


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def global_count(local_count: int, device: torch.device) -> int:
    """Sum eligible draws without assuming every rank has one."""
    if type(local_count) is not int or local_count < 0:
        raise ValueError("local_count must be a nonnegative integer")
    value = torch.tensor(local_count, device=device, dtype=torch.int64)
    if _distributed():
        dist.all_reduce(value)
    return int(value.item())


def finish_update(
    groups,
    optimizer: torch.optim.Optimizer | None,
    *,
    local_loss_sum: float,
    local_count: int,
    max_norm: float,
    device: torch.device,
) -> dict:
    """Synchronize summed gradients, normalize globally, clip, and step once.

    Callers backpropagate each eligible loss without division. Parameters unused
    on every rank retain ``grad=None``, so AdamW state and weight decay do not
    advance for native-only Context groups or skipped updates.
    """
    normalized = _unique(groups)
    parameters = [parameter for values in normalized.values() for parameter in values if parameter.requires_grad]
    count = global_count(local_count, device)
    reduced_loss = torch.tensor(local_loss_sum, device=device, dtype=torch.float64)
    if _distributed():
        dist.all_reduce(reduced_loss)
    if count == 0:
        for parameter in parameters:
            parameter.grad = None
        return {
            "updated": False,
            "updated_groups": [],
            "effective_batch": 0,
            "loss": 0.0,
            "grad_norm": 0.0,
        }

    if _distributed():
        presence = torch.tensor(
            [parameter.grad is not None for parameter in parameters],
            device=device,
            dtype=torch.uint8,
        )
        dist.all_reduce(presence)
        active_indices = presence.nonzero(as_tuple=True)[0].tolist()
        for index in active_indices:
            parameter = parameters[index]
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            dist.all_reduce(parameter.grad)
            parameter.grad.div_(count)
    else:
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(count)
    active = [parameter for parameter in parameters if parameter.grad is not None]
    if not active:
        raise RuntimeError("Eligible Stage 2 draws produced no trainable gradient")
    norm = torch.nn.utils.clip_grad_norm_(active, max_norm, error_if_nonfinite=True)
    if not math.isfinite(float(norm)):
        raise FloatingPointError("Non-finite Stage 2 gradient norm")
    if optimizer is not None:
        optimizer.step()
    active_ids = {id(parameter) for parameter in active}
    updated_groups = [
        name for name, values in normalized.items() if any(id(parameter) in active_ids for parameter in values)
    ]
    return {
        "updated": optimizer is not None,
        "updated_groups": updated_groups if optimizer is not None else [],
        "effective_batch": count,
        "loss": float(reduced_loss.item() / count),
        "grad_norm": float(norm),
    }


def group_gradient_norms(groups) -> dict[str, float]:
    values = {}
    for name, parameters in groups.items():
        norms = [parameter.grad.detach().float().norm() for parameter in parameters if parameter.grad is not None]
        values[name] = torch.stack(norms).norm().item() if norms else 0.0
    return values
