"""Select the Stage 2 training objective. Inference never needs this module."""

from __future__ import annotations

import math
from dataclasses import dataclass

LOSS_MODES = ("fm", "fm_mrs", "fm_mcd")
LOSS_VERSION = 1
_TYPE = "masked_flow_matching"
_MRS_KEYS = {"mrs_weight"}
_MCD_KEYS = {"mcd_weight", "mcd_tau", "mcd_residual_scale"}
_OPTIONS = {"fm": set(), "fm_mrs": _MRS_KEYS, "fm_mcd": _MCD_KEYS}


@dataclass(frozen=True)
class LossSettings:
    mode: str
    mrs_weight: float = 0.0
    mcd_weight: float = 0.0
    mcd_tau: float = 0.01
    mcd_residual_scale: float = 1.0

    @property
    def needs_mrs_projection(self) -> bool:
        return self.mode == "fm_mrs"

    @property
    def uses_mcd(self) -> bool:
        return self.mode == "fm_mcd" and self.mcd_weight > 0

    def to_config(self) -> dict:
        return {"type": _TYPE, "mode": self.mode, **{key: getattr(self, key) for key in sorted(_OPTIONS[self.mode])}}

    def training_signature(self) -> dict:
        # Historical Stage 2 signatures are hashed in the portable adapter.
        # Keep those exact forms for the unchanged FM and MRS objectives.
        config = self.to_config()
        if self.mode != "fm_mcd":
            del config["mode"]
        return config


def _number(value, name: str, *, positive: bool = False) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
        constraint = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a finite, {constraint} number")
    return float(value)


def resolve_loss(config: dict) -> LossSettings:
    """Validate an explicit objective or interpret the original FM/MRS YAML."""
    if not isinstance(config, dict) or config.get("type") != _TYPE:
        raise ValueError(f"Expected Stage 2 loss type={_TYPE}")
    options = config.keys() - {"type", "mode"}
    if "mode" not in config:
        if options - _MRS_KEYS:
            raise ValueError("Legacy Stage 2 loss only supports mrs_weight; MCD requires mode=fm_mcd")
        weight = _number(config.get("mrs_weight", 0.0), "mrs_weight")
        return LossSettings("fm_mrs", mrs_weight=weight) if weight else LossSettings("fm")
    mode = config["mode"]
    if mode not in LOSS_MODES:
        raise ValueError(f"Unknown Stage 2 loss mode {mode!r}; expected one of {LOSS_MODES}")
    if options - _OPTIONS[mode]:
        raise ValueError(f"Options {sorted(options - _OPTIONS[mode])} conflict with loss mode {mode}")
    if mode == "fm_mrs":
        return LossSettings(mode, mrs_weight=_number(config.get("mrs_weight", 0.1), "mrs_weight", positive=True))
    if mode == "fm_mcd":
        return LossSettings(
            mode,
            mcd_weight=_number(config.get("mcd_weight", 0.005), "mcd_weight"),
            mcd_tau=_number(config.get("mcd_tau", 0.01), "mcd_tau", positive=True),
            mcd_residual_scale=_number(config.get("mcd_residual_scale", 1.0), "mcd_residual_scale", positive=True),
        )
    return LossSettings(mode)


def select_loss(config: dict, mode: str | None, overrides: dict, *, legacy_cli: bool) -> LossSettings:
    """Apply only explicitly supplied CLI options, retaining relevant YAML defaults."""
    configured = resolve_loss(config)
    if mode is None and "mrs_weight" in overrides and legacy_cli:
        mode = "fm_mrs" if _number(overrides["mrs_weight"], "mrs_weight") else "fm"
        if mode == "fm":
            overrides = {k: v for k, v in overrides.items() if k != "mrs_weight"}
    selected = configured.mode if mode is None else mode
    base = configured.to_config() if selected == configured.mode else {"type": _TYPE, "mode": selected}
    return resolve_loss({**base, **overrides})
