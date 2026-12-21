"""Strict, self-contained Stage 2 adapter checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn

from hicod.oaca import OACAConfig, install_oaca, trainable_manifest
from hicod.schedule import JointConfig
from models.lora import MixedVideoLoRA, read_adapter_lora
from models.ltx import (
    OACA_CONTEXT_TIME,
    OACA_STAGE2_ARCHITECTURE,
    OACA_STAGE2_SPEC_VERSION,
    LTXVideo,
    adapter_weights,
    project_path,
    stage2_metadata,
)


def sha256_file(path: Path) -> str:
    """Return the immutable identity recorded for the Stage 1 source."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _oaca_dict(value: OACAConfig | dict) -> dict:
    return value.to_dict() if isinstance(value, OACAConfig) else OACAConfig.from_dict(value).to_dict()


def _hierarchical_dict(value: JointConfig | dict) -> dict:
    config = value if isinstance(value, JointConfig) else JointConfig(**value)
    return config.oaca_settings()


def _manifest(base: nn.Module) -> list[dict]:
    result = trainable_manifest(base)
    if not isinstance(result, list) or not result:
        raise ValueError("OACA did not expose a trainable parameter manifest")
    return json.loads(json.dumps(result, allow_nan=False))


def _context_parameters(base: nn.Module, manifest: list[dict]) -> dict[str, nn.Parameter]:
    parameters = dict(base.named_parameters())
    names = [row["name"] for row in manifest if row["role"] != "cooperative"]
    if len(names) != len(set(names)) or any(name not in parameters for name in names):
        raise ValueError("OACA manifest does not match the installed parameters")
    return {name: parameters[name] for name in names}


def stage2_weights(model: LTXVideo) -> dict[str, Tensor]:
    """Collect the current Cooperative and context roles without the backbone."""
    if model.stage2_spec is None:
        raise ValueError("Missing Stage 2 checkpoint specification")
    net = model.load_transformer()
    base = net.get_base_model() if hasattr(net, "get_base_model") else net
    if not hasattr(base, "hicod_oaca"):
        raise ValueError("Cannot save an incomplete OACA Stage 2 checkpoint")
    manifest = _manifest(base)
    if manifest != model.stage2_spec.get("trainable_manifest"):
        raise ValueError("Installed parameters differ from the Stage 2 manifest")
    weights = {"cooperative." + key: value.detach().contiguous().cpu() for key, value in adapter_weights(net).items()}
    weights.update(
        {
            "oaca." + name: value.detach().contiguous().cpu()
            for name, value in _context_parameters(base, manifest).items()
        }
    )
    if not weights or any(
        not value.is_floating_point() or not torch.isfinite(value).all() for value in weights.values()
    ):
        raise FloatingPointError("Invalid Stage 2 adapter weights")
    return weights


def _partition_weights(
    weights: dict[str, Tensor],
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    cooperative = {
        key.removeprefix("cooperative."): value for key, value in weights.items() if key.startswith("cooperative.")
    }
    context = {key.removeprefix("oaca."): value for key, value in weights.items() if key.startswith("oaca.")}
    if len(cooperative) + len(context) != len(weights) or not cooperative or not context:
        raise ValueError("Stage 2 weights have missing or unexpected role prefixes")
    return cooperative, context


def _restore_context(base: nn.Module, manifest: list[dict], state: dict[str, Tensor]) -> None:
    expected = _context_parameters(base, manifest)
    if state.keys() != expected.keys():
        raise ValueError("OACA weights are missing or unexpected")
    for name, tensor in state.items():
        target = expected[name]
        if (
            tensor.shape != target.shape
            or tensor.dtype != target.dtype
            or not tensor.is_floating_point()
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"Invalid OACA tensor {name}")
    with torch.no_grad():
        for name, tensor in state.items():
            expected[name].copy_(tensor)


def _verify_origin(path: str | Path, spec: dict) -> None:
    source = project_path(path)
    if not source.is_file() or sha256_file(source) != spec["stage1_origin"]["sha256"]:
        raise ValueError("Stage 1 adapter content does not match the checkpoint origin")


def load_original(
    model: LTXVideo,
    spec: dict,
    stage1_adapter: str | Path | None = None,
) -> nn.Module:
    """Load comparison A from the immutable Stage 1 origin recorded by Stage 2."""
    if spec.get("base") != model.base_identity or "stage1_origin" not in spec:
        raise ValueError("Stage 2 checkpoint and original comparison backbone differ")
    source = stage1_adapter or spec["stage1_origin"]["path"]
    _verify_origin(source, spec)
    path = project_path(source)
    relative = path.relative_to(project_path(".")).as_posix()
    net = model.load_transformer(adapter_path=relative)
    net.requires_grad_(False).eval()
    if model.stage2_spec is not None:
        raise RuntimeError("Original Stage 1 comparison must not install Stage 2 state")
    return net


def load_adapter(
    model: LTXVideo,
    *,
    stage1_adapter: str | Path | None = None,
    resume: str | Path | None = None,
    oaca: OACAConfig | dict | None = None,
    hierarchical: JointConfig | dict | None = None,
    trainable: bool = True,
) -> nn.Module:
    """Initialize from Stage 1 or restore a portable Stage 2 adapter exactly once."""
    requested_oaca = None if oaca is None else _oaca_dict(oaca)
    requested_hierarchy = None if hierarchical is None else _hierarchical_dict(hierarchical)
    if resume is not None:
        resume_path = project_path(resume)
        with safe_open(resume_path, framework="pt") as stream:
            spec = stage2_metadata(stream.metadata() or {})
        if spec is None:
            raise ValueError("Only a shared-block HiCoD OACA checkpoint can resume Stage 2")
        if spec["base"] != model.base_identity:
            raise ValueError("OACA checkpoint requires the same LTX backbone")
        if requested_oaca is not None and requested_oaca != spec["oaca"]:
            raise ValueError("Requested OACA mode or structure differs from the checkpoint")
        if requested_hierarchy is not None and requested_hierarchy != spec["hierarchical"]:
            raise ValueError("Requested hierarchical schedule differs from the checkpoint")
        if stage1_adapter is not None:
            _verify_origin(stage1_adapter, spec)
        cooperative, context = _partition_weights(load_file(resume_path))
        lora = MixedVideoLoRA.model_validate(spec["cooperative_lora"], strict=True)
        net = model.load_transformer(train_lora=trainable, adapter_lora=lora, adapter_state=cooperative)
        net.requires_grad_(False).eval()
        base = net.get_base_model() if hasattr(net, "get_base_model") else net
        modules = install_oaca(base, spec["oaca"])
        if spec["blocks"] != {
            "total": len(base.transformer_blocks),
            "memory_query": modules.config.resolve(len(base.transformer_blocks)),
        }:
            raise ValueError("Checkpoint block counts do not match the LTX backbone")
        actual_manifest = _manifest(base)
        if actual_manifest != spec["trainable_manifest"]:
            raise ValueError("Checkpoint manifest does not match the installed OACA architecture")
        _restore_context(base, actual_manifest, context)
        model.stage2_spec = spec
    else:
        if stage1_adapter is None:
            raise ValueError("Fresh OACA initialization requires a Stage 1 adapter")
        if requested_oaca is None or requested_hierarchy is None:
            raise ValueError("Fresh OACA initialization requires OACA and hierarchical settings")
        stage1_path = project_path(stage1_adapter)
        with safe_open(stage1_path, framework="pt") as stream:
            metadata = stream.metadata() or {}
        if stage2_metadata(metadata) is not None:
            raise ValueError("OACA initialization requires a Stage 1 adapter")
        if "hicod_lora" not in metadata:
            raise ValueError("Stage 1 adapter is missing HiCoD LoRA metadata")
        lora = read_adapter_lora(metadata["hicod_lora"])
        if not isinstance(lora, MixedVideoLoRA):
            raise TypeError("OACA requires a mixed video Stage 1 LoRA")
        relative = stage1_path.relative_to(project_path(".")).as_posix()
        net = model.load_transformer(train_lora=trainable, adapter_lora=lora, adapter_state=load_file(stage1_path))
        net.requires_grad_(False).eval()
        base = net.get_base_model() if hasattr(net, "get_base_model") else net
        modules = install_oaca(base, requested_oaca)
        manifest = _manifest(base)
        total_blocks = len(base.transformer_blocks)
        model.stage2_spec = {
            "architecture": OACA_STAGE2_ARCHITECTURE,
            "version": OACA_STAGE2_SPEC_VERSION,
            "context_time": OACA_CONTEXT_TIME,
            "base": model.base_identity,
            "hierarchical": requested_hierarchy,
            "oaca": requested_oaca,
            "blocks": {
                "total": total_blocks,
                "memory_query": modules.config.resolve(total_blocks),
            },
            "cooperative_lora": lora.model_dump(mode="json"),
            "stage1_origin": {"path": relative, "sha256": sha256_file(stage1_path)},
            "trainable_manifest": manifest,
        }
    modules.requires_grad_(trainable).train(trainable)
    return net
