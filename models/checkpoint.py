"""Portable V3 OACA checkpoint loading on top of a frozen Stage 1 adapter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from hicod.oaca import OACAConfig, install_oaca
from hicod.schedule import JointConfig
from models.lora import MixedVideoLoRA, read_adapter_lora
from models.ltx import LTXVideo, project_path, stage2_metadata


def sha256_file(path: Path) -> str:
    """Return the content identity used by a portable Stage 1 dependency."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _oaca_dict(value: OACAConfig | dict) -> dict:
    return value.to_dict() if isinstance(value, OACAConfig) else OACAConfig.from_dict(value).to_dict()


def _hierarchical_dict(value: JointConfig | dict) -> dict:
    config = value if isinstance(value, JointConfig) else JointConfig(**value)
    return asdict(config)


def load_adapter(
    model: LTXVideo,
    *,
    stage1_adapter: str | Path | None = None,
    resume: str | Path | None = None,
    oaca: OACAConfig | dict | None = None,
    hierarchical: JointConfig | dict | None = None,
    trainable: bool = True,
) -> nn.Module:
    """Load frozen Stage 1 exactly once, then install or restore V3 OACA."""
    if resume is None and stage1_adapter is None:
        raise ValueError("Fresh OACA initialization requires a Stage 1 adapter")
    if resume is None and (oaca is None or hierarchical is None):
        raise ValueError("Fresh OACA initialization requires OACA and hierarchical settings")

    spec = None
    resume_path = None
    requested_oaca = None if oaca is None else _oaca_dict(oaca)
    requested_hierarchy = None if hierarchical is None else _hierarchical_dict(hierarchical)
    if resume is not None:
        resume_path = project_path(resume)
        with safe_open(resume_path, framework="pt") as stream:
            spec = stage2_metadata(stream.metadata() or {})
        if spec is None:
            raise ValueError("Only a HiCoD V3 OACA checkpoint can resume Stage 2")
        if spec["base"] != model.base_identity:
            raise ValueError("OACA checkpoint requires the same LTX backbone")
        if requested_oaca is not None and requested_oaca != spec["oaca"]:
            raise ValueError("Requested OACA mode or structure differs from the checkpoint")
        if requested_hierarchy is not None and requested_hierarchy != spec["hierarchical"]:
            raise ValueError("Requested hierarchical schedule differs from the checkpoint")
        requested_oaca = spec["oaca"]
        requested_hierarchy = spec["hierarchical"]
        stage1_adapter = stage1_adapter or spec["stage1"]["path"]

    if stage1_adapter is None or requested_oaca is None or requested_hierarchy is None:
        raise RuntimeError("OACA checkpoint resolution did not produce a complete architecture")
    stage1_path = project_path(stage1_adapter)
    if not stage1_path.is_file():
        raise FileNotFoundError(
            f"Stage 1 adapter is missing at {stage1_path}; pass its relocated project-relative path"
        )
    with safe_open(stage1_path, framework="pt") as stream:
        stage1_metadata = stream.metadata() or {}
    if stage2_metadata(stage1_metadata) is not None:
        raise ValueError("OACA requires a Stage 1 adapter, not a Stage 2 checkpoint")
    if "hicod_lora" not in stage1_metadata:
        raise ValueError("Stage 1 adapter is missing HiCoD LoRA metadata")
    if not isinstance(read_adapter_lora(stage1_metadata["hicod_lora"]), MixedVideoLoRA):
        raise TypeError(f"OACA requires a mixed video Stage 1 LoRA. Check --stage1-adapter {stage1_adapter}")
    digest = sha256_file(stage1_path)
    if spec is not None and digest != spec["stage1"]["sha256"]:
        raise ValueError("Stage 1 adapter content does not match the OACA checkpoint")

    root = project_path(".")
    relative_stage1 = stage1_path.relative_to(root).as_posix()
    net = model.load_transformer(adapter_path=relative_stage1)
    net.requires_grad_(False).eval()
    modules = install_oaca(net.get_base_model(), requested_oaca)
    if spec is not None:
        assert resume_path is not None
        weights = load_file(resume_path)
        state = {key.removeprefix("oaca."): value for key, value in weights.items() if key.startswith("oaca.")}
        expected = modules.state_dict()
        if (
            state.keys() != expected.keys()
            or len(state) != len(weights)
            or any(
                tensor.shape != expected[key].shape
                or tensor.dtype != expected[key].dtype
                or not torch.isfinite(tensor).all()
                for key, tensor in state.items()
            )
        ):
            raise ValueError("OACA checkpoint weights are missing, unexpected, or invalid")
        modules.load_state_dict(state, strict=True)
        model.stage2_spec = {
            **spec,
            "stage1": {**spec["stage1"], "path": relative_stage1},
        }
    else:
        model.stage2_spec = {
            "architecture": "hicod_oaca",
            "version": 1,
            "base": model.base_identity,
            "hierarchical": requested_hierarchy,
            "oaca": requested_oaca,
            "stage1": {"path": relative_stage1, "sha256": digest},
        }
        stage2_metadata({"hicod_stage2": json.dumps(model.stage2_spec)})
    modules.requires_grad_(trainable).train(trainable)
    return net
