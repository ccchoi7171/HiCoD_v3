"""Training-only, first-local-read Memory Residual Supervision."""

import torch
from torch import Tensor, nn


def install_mrs_projection(model: nn.Module, base: nn.Module) -> nn.Linear:
    """Attach the training readout after all backbone and OACA initialization."""
    if hasattr(model, "mrs_projection"):
        raise ValueError("MRS projection is already installed")
    attention = base.transformer_blocks[0].attn1
    local_width = attention.to_v.out_features
    velocity_width = base.proj_out.out_features
    if local_width != attention.to_out[0].in_features or velocity_width != base.patchify_proj.in_features:
        raise ValueError("MRS requires matching local-attention values and patchified velocity dimensions")
    # Initialize on CPU in an isolated RNG scope. Moving this small readout to
    # the backbone device consumes no CUDA draws, including with multiple ranks.
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(local_width, velocity_width, bias=False, dtype=torch.float32, device="cpu")
        nn.init.normal_(head.weight, std=1e-3)
    model.mrs_projection = head.to(base.proj_out.weight.device)
    return model.mrs_projection


def memory_residual_loss(
    projection: torch.nn.Linear,
    delta_u: Tensor,
    owner_token_index: Tensor | None,
    token_indices: Tensor,
    residual_target: Tensor,
    active_count: int,
) -> Tensor:
    """Gather the exact supervised R rows and regress their detached velocity residuals."""
    if delta_u.ndim != 3 or delta_u.size(0) != 1 or not token_indices.numel():
        raise ValueError("MRS needs a nonempty selection of native R tokens")
    if owner_token_index is None:
        if delta_u.size(1) != active_count:
            raise ValueError("Dense MRS queries must cover the complete Active sequence")
        packed_indices = token_indices
    else:
        # OACA.prepare emits increasing absolute Active token IDs when R is sparse.
        if owner_token_index.shape != (delta_u.size(1),) or not owner_token_index.numel():
            raise ValueError("Sparse MRS queries must each have one Active token ID")
        packed_indices = torch.searchsorted(owner_token_index, token_indices).clamp_max(owner_token_index.numel() - 1)
        if not torch.equal(owner_token_index.index_select(0, packed_indices), token_indices):
            raise ValueError("MRS capture is missing a supervised Active token")
    with torch.autocast(delta_u.device.type, enabled=False):
        prediction = projection(delta_u[0].index_select(0, packed_indices).float())
        if prediction.shape != residual_target.shape:
            raise ValueError("MRS projection and detached velocity residual must have identical shapes")
        return (prediction - residual_target).square().mean()
