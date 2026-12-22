"""Small, real LTX video blocks and deterministic mixed-noise windows."""

import torch
from ltx_core.model.transformer.model import LTXModel, LTXModelType
from ltx_core.types import VIDEO_SCALE_FACTORS
from peft import LoraConfig, get_peft_model

from hicod.context import ContextInput
from hicod.denoising import training_pair
from hicod.dit import predict_joint
from hicod.memory import ObservationMemoryBank, select_memory
from hicod.oaca import OACAConfig
from models.ltx import LTXVideo


def tiny_backbone(blocks: int = 1, *, channels: int = 8) -> LTXModel:
    model = LTXModel(
        model_type=LTXModelType.VideoOnly,
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=channels,
        out_channels=channels,
        num_layers=blocks,
        cross_attention_dim=64,
        apply_gated_attention=True,
        cross_attention_adaln=True,
        use_keyframes_abs_pos_embedding=True,
        double_precision_rope=True,
    )
    # The real loader fills these tensors from a checkpoint.
    for name, parameter in model.named_parameters():
        if "scale_shift_table" in name or name == "keyframes_abs_pos_embedding":
            torch.nn.init.normal_(parameter, std=0.15)
    return model


def make_model(dtype=torch.float32, *, blocks=2) -> LTXVideo:
    torch.manual_seed(4379)
    model = LTXVideo(device="cpu", precision="bf16" if dtype == torch.bfloat16 else "fp32")
    model.scale_factors = VIDEO_SCALE_FACTORS
    model.transformer = get_peft_model(
        tiny_backbone(blocks).to(dtype),
        LoraConfig(r=4, lora_alpha=4, target_modules=model._strategy["lora"]["target_modules"]),
    )
    model.requires_grad_(False).eval()
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            parameter.normal_(std=0.08)
    return model


def oaca_config(mode: str = "v_only", *, reference_policy: str = "midpoint") -> dict:
    return OACAConfig(
        mode=mode,
        reference_policy=reference_policy,
        context_lora={"rank": 4, "alpha": 4, "dropout": 0.0},
        context_head_dim=4,
    ).to_dict()


def joint_case(model, ids=(24, 32, 40), *, policy="midpoint", active_gap=None):
    total = ids[-1] + 1
    refs = select_memory(ids, ids, num_frames=total, policy=policy, active_gap=active_gap)
    packed = tuple(sorted(set(ids).union(*refs.values())))
    bank = ObservationMemoryBank(
        torch.randn(8, len(packed), 3, 2),
        1 + 8 * (total - 1),
        24,
        (4, 4),
        (0, 1, 3, 3),
        original_ids=packed,
        total_frames=total,
    )
    clean = torch.randn(8, len(ids), 4, 4)
    window, target = training_pair(
        model,
        bank,
        clean,
        ids,
        torch.tensor([0.4, 1.0, 0.2]),
        torch.randn_like(clean[None]),
        active_only=True,
        observation_context=ContextInput.from_references(bank, ids, refs, policy=policy, active_gap=active_gap),
    )
    return window, target, torch.randn(1, 5, 64), torch.ones(1, 5, dtype=torch.long)


def predict(model, case, **kwargs):
    window, _, text, mask = case
    return predict_joint(model, window, text, mask, prompt_sigma=0.5, **kwargs)
