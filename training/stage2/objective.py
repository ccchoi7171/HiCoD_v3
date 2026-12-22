"""Compatibility imports for existing Stage 2 training and evaluation scripts."""

from training.losses.common import OACALossResult, active_validity
from training.losses.common import memory_token_indices as mrs_token_indices
from training.losses.factory import resolve_loss
from training.losses.flow_matching import oaca_loss
from training.losses.mrs import memory_residual_loss

__all__ = [
    "OACALossResult", "active_validity", "memory_residual_loss", "mrs_token_indices", "oaca_loss", "validate_oaca_loss",
]


def validate_oaca_loss(cfg: dict) -> None:
    resolve_loss(cfg)
