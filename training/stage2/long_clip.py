"""Frozen Stage 1 and OACA checkpoint initialization.

Stage 2 training uses active.read_draw and active.prepare on global IDs.
"""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn

from hicod.denoising import training_pair
from hicod.dit import JointInput
from hicod.memory import build_observation_memory
from hicod.oaca import OACAConfig, install_oaca
from models.lora import MixedVideoLoRA, read_adapter_lora
from models.ltx import LTXVideo, project_path, stage2_metadata
from training.observation import encode_bank
from training.stage2.sampling import Stage2Layout


def load_adapter(
    model: LTXVideo,
    *,
    stage1_adapter: str | Path | None = None,
    resume: str | Path | None = None,
    oaca: dict | None = None,
    hierarchical: dict | None = None,
    trainable: bool = True,
) -> nn.Module:
    """Load frozen Stage 1 exactly once, then install or restore OACA.

    A resume checkpoint stores OACA only and identifies its Stage 1 dependency
    by both a movable project-relative path and its file digest.
    """
    if resume is None and stage1_adapter is None:
        raise ValueError("Fresh OACA initialization requires a Stage 1 adapter")
    if resume is None and (oaca is None or hierarchical is None):
        raise ValueError("Fresh OACA initialization requires OACA and hierarchical settings")

    spec = None
    if resume is not None:
        resume_path = project_path(resume)
        with safe_open(resume_path, framework="pt") as stream:
            spec = stage2_metadata(stream.metadata() or {})
        if not spec or spec.get("architecture") != "hicod_oaca":
            raise ValueError("Only a HiCoD OACA checkpoint can resume V3")
        if spec["base"] != model.base_identity:
            raise ValueError("OACA checkpoint requires the same LTX backbone")
        if oaca is not None and OACAConfig.from_dict(oaca).to_dict() != spec["oaca"]:
            raise ValueError("Requested OACA mode or structure differs from the checkpoint")
        if hierarchical is not None and hierarchical != spec["hierarchical"]:
            raise ValueError("Requested hierarchical schedule differs from the checkpoint")
        oaca = spec["oaca"]
        hierarchical = spec["hierarchical"]
        stage1_adapter = stage1_adapter or spec["stage1"]["path"]

    if stage1_adapter is None or oaca is None or hierarchical is None:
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
    digest = _sha256(stage1_path)
    if spec is not None and digest != spec["stage1"]["sha256"]:
        raise ValueError("Stage 1 adapter content does not match the OACA checkpoint")

    net = model.load_transformer(
        train_lora=True,
        adapter_path=stage1_path.relative_to(project_path(".")),
        inherit_lora_rank=True,
    )
    net.requires_grad_(False).eval()
    base = net.get_base_model()
    modules = install_oaca(base, OACAConfig.from_dict(oaca).to_dict())
    if spec is not None and resume is not None:
        weights = load_file(resume_path)
        state = {key.removeprefix("oaca."): value for key, value in weights.items() if key.startswith("oaca.")}
        expected = modules.state_dict()
        if (
            state.keys() != expected.keys()
            or any(
                tensor.shape != expected[key].shape
                or tensor.dtype != expected[key].dtype
                or not torch.isfinite(tensor).all()
                for key, tensor in state.items()
            )
            or len(state) != len(weights)
        ):
            raise ValueError("OACA checkpoint weights are missing, unexpected, or invalid")
        modules.load_state_dict(state, strict=True)
        model.stage2_spec = {
            **spec,
            "stage1": {
                **spec["stage1"],
                "path": str(stage1_path.relative_to(project_path("."))),
            },
        }
    else:
        model.stage2_spec = {
            "architecture": "hicod_oaca",
            "version": 1,
            "base": model.base_identity,
            "hierarchical": hierarchical,
            "oaca": OACAConfig.from_dict(oaca).to_dict(),
            "stage1": {
                "path": str(stage1_path.relative_to(project_path("."))),
                "sha256": digest,
            },
        }
        stage2_metadata({"hicod_stage2": json.dumps(model.stage2_spec)})
    modules.requires_grad_(trainable).train(trainable)
    return net


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_pair(
    model: LTXVideo, item: dict, layout: Stage2Layout, sigmas: Tensor, noise: Tensor
) -> tuple[JointInput, Tensor]:
    """Build references in original video time, including the real right flank."""
    ids = layout.indices
    if tuple(item["mask_metadata"]["latent_range"]) != (0, ids[-1] + layout.radius + 1):
        raise ValueError("Load a Stage 2 prefix with dataset.load_clip(..., layout=layout)")
    bank = encode_bank(model, item)
    memory = build_observation_memory(bank, None, ids, ids, noise.device, clip_radius=layout.radius)
    return training_pair(model, bank, item["gt"], ids, sigmas, noise, memory=memory)
