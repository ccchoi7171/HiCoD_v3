"""Checkpoint, resume, and accumulated-update helpers for fixed Stage 1 and OACA."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from models.ltx import (
    OACA_STAGE2_ARCHITECTURE,
    LTXVideo,
    adapter_weights,
    stage2_metadata,
)
from training.losses.factory import LOSS_VERSION, LossSettings, resolve_loss


def checkpoint_mrs_weight(metadata: dict[str, str]) -> float:
    """Legacy portable adapters have no training-objective marker."""
    if "hicod_mrs_weight" not in metadata:
        return 0.0
    try:
        weight = float(metadata["hicod_mrs_weight"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid MRS weight in Stage 2 checkpoint metadata") from exc
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("Invalid MRS weight in Stage 2 checkpoint metadata")
    return weight


def _configured_loss(data: dict) -> LossSettings | None:
    config = data.get("config", {})
    if not isinstance(config, dict):
        raise TypeError("Invalid Stage 2 training configuration")
    if "loss" in config:
        return resolve_loss(config["loss"])
    # Native runs before MRS stored this unambiguous strategy.
    if data.get("strategy") == "context_warmup_then_joint_masked_flow":
        return LossSettings("fm")
    return None


def checkpoint_loss(metadata: dict, snapshot: dict | None = None) -> LossSettings | None:
    """Read the versioned objective or infer a legacy objective from consistent evidence."""
    marker = checkpoint_mrs_weight(metadata)
    keys = {"hicod_loss_mode", "hicod_loss_config", "hicod_loss_version"}
    saved: LossSettings | None
    if keys.intersection(metadata):
        if not keys <= metadata.keys() or metadata["hicod_loss_version"] != str(LOSS_VERSION):
            raise ValueError("Incomplete or unsupported Stage 2 loss metadata")
        config = json.loads(metadata["hicod_loss_config"])
        saved = resolve_loss(config)
        if saved.to_config() != config or saved.mode != metadata["hicod_loss_mode"] or saved.mrs_weight != marker:
            raise ValueError("Inconsistent Stage 2 loss mode, configuration or MRS marker")
    else:
        saved = LossSettings("fm_mrs", mrs_weight=marker) if marker else None
    if snapshot is None:
        return saved
    data = snapshot.get("data")
    if not isinstance(data, dict):
        raise TypeError("Missing Stage 2 training configuration")
    recorded = _configured_loss(data)
    if recorded is not None:
        if not keys.intersection(metadata) and recorded.mode == "fm_mcd":
            raise ValueError("MCD resume requires its versioned loss metadata")
        if saved is not None and saved != recorded:
            raise ValueError("Stage 2 loss differs between adapter and paired training configuration")
        saved = recorded
    optimizer = snapshot.get("optimizer")
    if (
        not isinstance(optimizer, dict)
        or "param_groups" not in optimizer
        or not isinstance(optimizer["param_groups"], list)
    ):
        raise ValueError("Invalid Stage 2 optimizer configuration metadata")
    groups = optimizer["param_groups"]
    names = {group.get("name") for group in groups if isinstance(group, dict)}
    has_projection = "mrs_projection" in snapshot
    if ("mrs" in names) != has_projection or (saved is not None and saved.needs_mrs_projection != has_projection):
        raise ValueError("Stage 2 loss mode, MRS projection and optimizer groups disagree")
    if saved is None and {"cooperative", "context", "gate"} <= names <= {"cooperative", "context", "gate", "score"}:
        # A legacy optimizer without a training head predates MCD.
        saved = LossSettings("fm")
    return saved


def _check_mrs_group(optimizer: torch.optim.Optimizer, head: torch.nn.Linear | None) -> None:
    groups = [group["params"] for group in optimizer.param_groups if group.get("name") == "mrs"]
    matches = not groups if head is None else len(groups) == 1 and len(groups[0]) == 1 and groups[0][0] is head.weight
    if not matches:
        raise ValueError("MRS optimizer group must contain exactly the training projection weight")


def _check_mrs_tensor(head: torch.nn.Linear, value: torch.Tensor) -> None:
    if (
        not isinstance(head, torch.nn.Linear)
        or head.bias is not None
        or head.weight.dtype != torch.float32
        or not isinstance(value, torch.Tensor)
        or value.shape != head.weight.shape
        or value.dtype != torch.float32
        or not torch.isfinite(value).all()
    ):
        raise ValueError("Invalid MRS projection weight, expected a finite FP32 tensor matching the bias-free head")


def save_checkpoint(
    path: Path,
    model: LTXVideo,
    optimizer: torch.optim.Optimizer,
    step: int,
    device: torch.device,
    data_spec: dict,
    *,
    stage_state: dict | None = None,
) -> str:
    """Publish portable adapter weights and matching local optimizer/RNG state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    stage2 = data_spec.get("stage") == "stage2"
    loss: LossSettings | None = None
    if stage2:
        from models.checkpoint import stage2_weights

        loss = _configured_loss(data_spec)
        if loss is None:
            raise ValueError("Missing Stage 2 training objective in checkpoint configuration")
        head = getattr(model, "mrs_projection", None)
        if loss.needs_mrs_projection != (head is not None):
            raise ValueError("MRS training objective and installed projection differ")
        _check_mrs_group(optimizer, head)
        if head is not None:
            _check_mrs_tensor(head, head.weight)
        if not model.stage2_spec:
            raise ValueError("Missing Stage 2 checkpoint specification")
        fingerprint = data_spec.get("index")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("Missing Stage 2 split fingerprint")
        settings = hashlib.sha256(json.dumps(data_spec, sort_keys=True, allow_nan=False).encode()).hexdigest()
        model.stage2_spec = {
            **model.stage2_spec,
            "split_fingerprint": fingerprint,
            "settings_fingerprint": settings,
        }
        encoded = json.dumps(model.stage2_spec, allow_nan=False)
        stage2_metadata({"hicod_stage2": encoded})
        if model.stage2_spec.get("architecture") != OACA_STAGE2_ARCHITECTURE:
            raise ValueError("Only OACA Stage 2 checkpoints can be written by V3")
        weights = stage2_weights(model)
        lora = None
    else:
        lora = model.strategy_config.lora
        assert lora is not None
        weights = {k: v.contiguous().cpu() for k, v in adapter_weights(model.load_transformer()).items()}
    if not all(torch.isfinite(t).all() for t in weights.values()):
        raise FloatingPointError("Non-finite adapter weights")
    metadata = {"step": str(step), "run_id": token}
    if lora is not None:
        metadata["hicod_lora"] = lora.model_dump_json()
    state = {
        "step": step,
        "run_id": token,
        "optimizer": optimizer.state_dict(),
        "data": data_spec,
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if loss is not None:
        metadata["hicod_stage2"] = encoded
        metadata["hicod_loss_mode"] = loss.mode
        metadata["hicod_loss_config"] = json.dumps(loss.to_config(), allow_nan=False, sort_keys=True)
        metadata["hicod_loss_version"] = str(LOSS_VERSION)
        if head is not None:
            metadata["hicod_mrs_weight"] = str(loss.mrs_weight)
            state["mrs_projection"] = head.weight.detach().contiguous().cpu()
    if stage_state is not None:
        state["stage2" if stage2 else "stage1"] = stage_state
        if "validation" in stage_state:
            metadata["hicod_validation"] = json.dumps(stage_state["validation"])
    state_path = path.with_suffix(".pt")
    tmp = path.with_suffix(".safetensors.tmp")
    tmp_state = state_path.with_suffix(".pt.tmp")
    save_file(weights, tmp, metadata=metadata)
    torch.save(state, tmp_state)
    tmp_state.replace(state_path)
    tmp.replace(path)
    return token


def resume(
    path: Path,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    data_spec: dict,
    *,
    stage_state: dict | None = None,
    mrs_projection: torch.nn.Linear | None = None,
) -> int:
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
    stage2 = data_spec.get("stage") == "stage2"
    spec = stage2_metadata(metadata) if stage2 else None
    if stage2 and spec is None:
        raise ValueError("Missing HiCoD OACA Stage 2 checkpoint metadata")
    state = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    if spec is not None:
        _validate_oaca_pair(state, metadata, spec, mrs_projection, requested=_configured_loss(data_spec))
        _check_mrs_group(optimizer, mrs_projection)
        _validate_oaca_optimizer(optimizer, state)
        # torch.set_rng_state would otherwise discover corruption after the
        # optimizer and readout had already been overwritten.
        try:
            torch.Generator(device="cpu").set_state(state["rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.Generator(device=device).set_state(state["cuda_rng"])
        except (TypeError, RuntimeError) as exc:
            raise ValueError("Invalid OACA checkpoint RNG state") from exc
    if metadata.get("run_id") != state["run_id"]:
        raise ValueError("The adapter and optimizer checkpoint are not a matching pair")
    if state["data"] != data_spec:
        raise ValueError("Dataset, noise schedule or training configuration changed since checkpoint")
    if stage_state is not None:
        from training.validation import checkpoint_progress

        progress = checkpoint_progress(path, state)
    optimizer.load_state_dict(state["optimizer"])
    if mrs_projection is not None:
        with torch.no_grad():
            mrs_projection.weight.copy_(state["mrs_projection"])
    torch.set_rng_state(state["rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    if stage_state is not None:
        stage_state.update(progress)
    return state["step"]


def load_mrs_projection(path: Path, head: torch.nn.Linear, weight: float) -> None:
    """Restore only the trained readout for a backward probe, leaving optimizer and RNG untouched."""
    with safe_open(path, framework="pt") as stream:
        metadata = stream.metadata() or {}
    spec = stage2_metadata(metadata)
    if spec is None or weight <= 0:
        raise ValueError("MRS dry-run requires a Stage 2 checkpoint with the requested training objective")
    snapshot = torch.load(path.with_suffix(".pt"), map_location="cpu", mmap=True, weights_only=True)
    _validate_oaca_pair(snapshot, metadata, spec, head, requested=LossSettings("fm_mrs", mrs_weight=weight))
    with torch.no_grad():
        head.weight.copy_(snapshot["mrs_projection"])


def _validate_oaca_pair(
    snapshot: dict, metadata: dict, spec: dict, head: torch.nn.Linear | None, *, requested: LossSettings | None = None
) -> None:
    """Bind the optional training head to the same adapter, step and hashed objective."""
    if not isinstance(snapshot, dict) or "stage2" not in snapshot:
        raise ValueError("Invalid paired OACA checkpoint")
    loss = checkpoint_loss(metadata, snapshot)
    if loss is None:
        # Before explicit metadata only FM/MRS existed. An explicit legacy
        # choice can disambiguate the old state, never reinterpret it as MCD.
        if requested is None or requested.mode == "fm_mcd":
            raise ValueError("Unknown legacy Stage 2 objective; specify its original loss mode and configuration")
        loss = requested
    if requested is not None and requested != loss:
        raise ValueError("Stage 2 resume requires the original loss; use --init-stage2-adapter for fresh training")
    if loss.needs_mrs_projection != (head is not None):
        raise ValueError("MRS checkpoint and requested training projection differ")
    required = {"step", "run_id", "optimizer", "data", "rng", "cuda_rng", "stage2"}
    if loss.needs_mrs_projection:
        required.add("mrs_projection")
    if (
        not isinstance(snapshot, dict)
        or set(snapshot) != required
        or not isinstance(snapshot["stage2"], dict)
        or type(snapshot["step"]) is not int
        or snapshot["step"] < 0
        or not isinstance(snapshot["run_id"], str)
        or not snapshot["run_id"]
    ):
        raise ValueError("Invalid paired OACA checkpoint state fields")
    if metadata.get("run_id") != snapshot["run_id"] or metadata.get("step") != str(snapshot["step"]):
        raise ValueError("The adapter and optimizer checkpoint are not a matching pair")
    data = snapshot["data"]
    if not isinstance(data, dict):
        raise TypeError("Invalid Stage 2 optimizer configuration metadata")
    settings = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if spec["settings_fingerprint"] != settings or spec["split_fingerprint"] != data.get("index"):
        raise ValueError("Stage 2 settings or split fingerprint differs from its paired state")
    if head is not None:
        _check_mrs_tensor(head, snapshot["mrs_projection"])


def _validate_oaca_optimizer(optimizer: torch.optim.Optimizer, snapshot: dict) -> None:
    """Validate AdamW groups and moments before restoring any training state."""
    saved = snapshot["optimizer"]
    saved_groups = saved.get("param_groups") if isinstance(saved, dict) else None
    if (
        not isinstance(saved_groups, list)
        or len(saved_groups) != len(optimizer.param_groups)
        or any(
            not isinstance(group, dict)
            or not isinstance(group.get("params"), list)
            or len(group["params"]) != len(actual["params"])
            or group.get("name") != actual.get("name")
            for group, actual in zip(saved_groups, optimizer.param_groups, strict=True)
        )
    ):
        raise ValueError("Optimizer parameter groups do not match the checkpoint architecture")
    state = saved.get("state")
    if not isinstance(state, dict) or set(saved) != {"state", "param_groups"}:
        raise ValueError("Invalid OACA optimizer state fields")
    parameters: dict[int, torch.nn.Parameter] = {}
    for saved_group, actual_group in zip(saved_groups, optimizer.param_groups, strict=True):
        saved_ids = saved_group.get("params")
        actual = actual_group.get("params")
        if not isinstance(saved_ids, list) or not isinstance(actual, list):
            raise TypeError("Invalid OACA optimizer parameter identifiers")
        for identifier, parameter in zip(saved_ids, actual, strict=True):
            if type(identifier) is not int or identifier in parameters or not isinstance(parameter, torch.nn.Parameter):
                raise ValueError("Invalid OACA optimizer parameter identifiers")
            parameters[identifier] = parameter
    if set(state) - parameters.keys():
        raise ValueError("OACA optimizer state references an unknown parameter")
    # Stage 2A freezes Cooperative LoRA and native-only draws leave Context
    # groups unused. AdamW correctly has no state for those parameters yet.
    moments = {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}
    for identifier, values in state.items():
        parameter = parameters[identifier]
        if not isinstance(values, dict) or set(values) - ({"step"} | moments):
            raise ValueError("Invalid OACA optimizer parameter state")
        if values and not {"step", "exp_avg", "exp_avg_sq"} <= values.keys():
            raise ValueError("Incomplete OACA AdamW parameter state")
        for name, value in values.items():
            if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
                raise ValueError("OACA optimizer state contains an invalid tensor")
            if name == "step":
                if value.numel() != 1:
                    raise ValueError("OACA optimizer step must be scalar")
            elif value.shape != parameter.shape or value.dtype != parameter.dtype:
                raise ValueError("OACA optimizer moment shape or dtype does not match its parameter")
    if "mrs_projection" in snapshot:
        by_name = {group["name"]: group for group in saved_groups}
        head_group, context_group = by_name["mrs"], by_name["context"]
        policy = set(head_group) | set(context_group)
        if any(head_group.get(key) != context_group.get(key) for key in policy - {"name", "params"}):
            raise ValueError("Saved MRS optimizer policy differs from the Context group")
        updates = snapshot["stage2"].get("group_updates")
        if updates is not None:
            head_state = state.get(head_group["params"][0], {})
            head_steps = head_state["step"].item() if head_state else 0
            count = updates.get("mrs") if isinstance(updates, dict) else None
            if type(count) is not int or not 0 <= count <= snapshot["step"] or head_steps != count:
                raise ValueError("Saved MRS optimizer moments and group update count differ")


def load_lora(model: LTXVideo, adapter_path: str | None) -> dict[str, torch.nn.Parameter]:
    net = model.load_transformer(train_lora=True, adapter_path=adapter_path)
    if getattr(model, "stage2_spec", None):
        raise ValueError("Use the Stage 2 runner for Stage 2 checkpoints")
    trainable = {k: p for k, p in net.named_parameters() if p.requires_grad}
    if not trainable or any(".lora_" not in k for k in trainable):
        raise RuntimeError("Only LoRA parameters may receive gradients")
    return trainable


def accumulated_step(
    params: list[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer | None,
    losses: Iterator[torch.Tensor],
    count: int,
    max_norm: float,
    *,
    probe: torch.Tensor | None = None,
    global_count: int | None = None,
) -> tuple[float, float, float]:
    """Average over actual examples, including uneven shards of the last Stage 1 group."""
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    divisor = count if global_count is None else global_count
    total = 0.0
    for _, loss in zip(range(count), losses, strict=True):
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        (loss / divisor).backward()
        total += loss.item() / divisor
    if global_count is not None:
        # Only the LoRA tensors are trainable. Synchronize once per group before
        # clipping, including ranks with no examples in a partial final update.
        for param in params:
            if param.grad is None:
                if count:
                    raise RuntimeError("Missing Stage 1 LoRA gradient")
                param.grad = torch.zeros_like(param)
            torch.distributed.all_reduce(param.grad)
        reduced = torch.tensor(total, device=params[0].device, dtype=torch.float64)
        torch.distributed.all_reduce(reduced)
        total = reduced.item()
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
    delta = 0.0
    if optimizer is not None:
        before = probe.detach().clone() if probe is not None else None
        optimizer.step()
        if probe is not None and before is not None:
            delta = (probe.detach() - before).abs().max().item()
    return total, norm.item(), delta
