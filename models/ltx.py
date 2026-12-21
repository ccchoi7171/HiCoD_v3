"""Shared LTX-2.5 video model. Inputs and outputs stay in LTX's native units."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import yaml
from ltx_core.components.patchifiers import VideoLatentPatchifier, get_pixel_coords
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.devices import cleanup_accelerator_memory
from ltx_core.loader import LoraPathStrengthAndSDOps, select_destinations
from ltx_core.loader.shell import create_shell
from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_core.model.transformer import (
    LTXV_MODEL_COMFY_RENAMING_MAP,
    LTXVideoOnlyModelConfigurator,
    Modality,
    TokenTimesteps,
)
from ltx_core.types import (
    DenoiseMask,
    LatentState,
    SpatioTemporalScaleFactors,
    VideoLatentShape,
)
from ltx_trainer import model_loader
from torch import Tensor, nn

from models.lora import MixedVideoLoRA, read_adapter_lora

if TYPE_CHECKING:
    from ltx_core.text_encoders.gemma import EmbeddingsProcessor, LTXGemmaTextEncoder
    from ltx_core.tiling import TilingConfig
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_trainer.timestep_samplers import TimestepSampler
    from ltx_trainer.training_strategies.flexible import FlexibleStrategyConfig
    from ltx_trainer.training_strategies.flexible.conditioning import (
        ModalityProcessingResult,
    )


ROOT = Path(__file__).resolve().parents[1]
LatentBox = tuple[int, int, int, int]  # Half-open (y1, x1, y2, x2) on the full latent grid.


def project_path(value: str | Path) -> Path:
    """Resolve a project-relative path independently of the process working directory."""
    path = (ROOT / value).resolve()
    if Path(value).is_absolute() or not path.is_relative_to(ROOT):
        raise ValueError(f"Use a path relative to the HiCoD root: {value}")
    return path


def align_frames(video: torch.Tensor, temporal_scale: int, mode: str) -> tuple[torch.Tensor, int]:
    """Align frames to the causal VAE rule F = 1 + k * temporal_scale."""
    frames = video.shape[0]
    if frames < 1:
        raise ValueError("Input video has no frames")
    remainder = (frames - 1) % temporal_scale
    if remainder == 0:
        return video, 0
    if mode == "trim":
        return video[: frames - remainder], -remainder
    if mode == "pad":
        count = temporal_scale - remainder
        return torch.cat((video, video[-1:].expand(count, -1, -1, -1))), count
    raise ValueError("frame_alignment must be 'trim' or 'pad'")


def positions_from_bounds(bounds: Tensor, scale_factors: SpatioTemporalScaleFactors, fps: float | Tensor) -> Tensor:
    """Convert absolute latent bounds [B,3,N,2] to LTX seconds and canvas pixels."""
    rates = torch.as_tensor(fps, dtype=torch.float64)
    if rates.numel() not in (1, bounds.shape[0]) or not torch.all(torch.isfinite(rates) & (rates > 0)):
        raise ValueError("Expected one positive finite FPS value or one per video")
    coords = get_pixel_coords(bounds, scale_factors, causal_fix=True).float()
    # Match flexible.conditioning.positions_for on both CPU and CUDA.
    rates = rates.reshape(-1, 1, 1).to(bounds.device)
    if bounds.is_cuda:
        coords[:, 0] *= rates.reciprocal().float()
    else:
        coords[:, 0] /= rates.float()
    return coords


def adapter_weights(net: nn.Module) -> dict[str, Tensor]:
    """Use the same adapter keys as FlexibleStrategy.collect_checkpoint."""
    from peft import get_peft_model_state_dict

    return {
        "diffusion_model." + key.removeprefix("base_model.model."): value
        for key, value in get_peft_model_state_dict(net).items()
    }


def _validate_base_identity(base: object) -> None:
    if (
        not isinstance(base, dict)
        or set(base) != {"backbone", "revision", "patch_size", "model_path"}
        or any(not isinstance(base[key], str) or not base[key] for key in ("backbone", "revision", "model_path"))
        or type(base["patch_size"]) is not int
        or base["patch_size"] < 1
    ):
        raise ValueError("Invalid HiCoD Stage 2 base-model metadata")


def stage2_metadata(metadata: dict[str, str]) -> dict | None:
    """Read the portable Stage 2 contract before building a multi-billion parameter model."""
    if "hicod_stage2" not in metadata:
        return None
    spec = json.loads(metadata["hicod_stage2"])
    if not isinstance(spec, dict):
        raise TypeError("Invalid or unsupported HiCoD Stage 2 adapter")
    if spec.get("architecture") == "hicod_oaca":
        fields = {"architecture", "version", "base", "hierarchical", "oaca", "stage1"}
        if set(spec) != fields or type(spec["version"]) is not int or spec["version"] != 1:
            raise ValueError("Invalid or unsupported HiCoD OACA checkpoint schema")
        if not isinstance(spec["hierarchical"], dict):
            raise TypeError("Invalid HiCoD OACA model or schedule metadata")
        _validate_base_identity(spec["base"])
        stage1 = spec["stage1"]
        if (
            not isinstance(stage1, dict)
            or set(stage1) != {"path", "sha256"}
            or not isinstance(stage1["path"], str)
            or not stage1["path"]
            or not isinstance(stage1["sha256"], str)
            or len(stage1["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in stage1["sha256"])
        ):
            raise ValueError("Invalid HiCoD OACA Stage 1 adapter identity")
        project_path(stage1["path"])
        from hicod.oaca import OACAConfig
        from inference.hierarchical import JointConfig

        normalized = OACAConfig.from_dict(spec["oaca"]).to_dict()
        if normalized != spec["oaca"]:
            raise ValueError("HiCoD OACA settings are not in canonical form")
        hierarchy = asdict(JointConfig(**spec["hierarchical"]))
        if hierarchy != spec["hierarchical"] or hierarchy["schedule_version"] != "v2":
            raise ValueError("HiCoD OACA hierarchical settings are not in canonical form")
        return spec

    if "hicod_lora" not in metadata:
        raise ValueError("Invalid or unsupported HiCoD legacy Stage 2 adapter")
    version = spec.get("version")
    if type(version) is not int:
        raise ValueError("Invalid or unsupported HiCoD Stage 2 adapter")
    expected = {
        1: {"version", "base", "correction", "hierarchical", "loss"},
        2: {"version", "base", "hierarchical", "utility"},
        3: {"version", "base", "hierarchical", "utility"},
    }.get(version)
    if version == 4:
        raise ValueError(
            "HiCoD V2 fusion checkpoints are not supported by V3; use the V2 repository for CAFN inference"
        )
    if expected is None or set(spec) != expected:
        raise ValueError("Invalid or unsupported HiCoD Stage 2 adapter")
    if not isinstance(spec["hierarchical"], dict):
        raise TypeError("Invalid HiCoD Stage 2 model or schedule metadata")
    base = spec["base"]
    _validate_base_identity(base)
    from inference.hierarchical import JointConfig

    hierarchy = spec["hierarchical"]
    JointConfig(**hierarchy)
    if version == 1:
        from training.stage2.objective import validate_loss

        correction = spec["correction"]
        if not isinstance(correction, dict) or set(correction) != {
            "enabled",
            "blocks",
            "rank",
            "gate_bias",
        }:
            raise ValueError("Invalid legacy Stage 2 correction metadata")
        blocks = correction["blocks"]
        if (
            type(correction["enabled"]) is not bool
            or type(correction["rank"]) is not int
            or correction["rank"] < 1
            or type(correction["gate_bias"]) not in (int, float)
            or not torch.isfinite(torch.tensor(correction["gate_bias"], dtype=torch.float64))
            or not isinstance(blocks, list)
            or (correction["enabled"] and not blocks)
            or any(type(block) is not int or block < 0 for block in blocks)
            or len(set(blocks)) != len(blocks)
        ):
            raise ValueError("Invalid legacy Stage 2 correction metadata")
        validate_loss(spec["loss"])
    elif version in (2, 3):
        from hicod.utility import validate_utility

        validate_utility(spec["utility"], legacy=version == 2)
    return spec


def _restore_stage2(base: nn.Module, spec: dict, weights: dict[str, Tensor], trainable: bool) -> None:
    """Consume the versioned Stage 2 tensors, leaving only LoRA for the PEFT loader."""
    if spec.get("architecture") == "hicod_oaca":
        raise ValueError("OACA checkpoints must be loaded through training.stage2.long_clip.load_adapter")
    name = "correction" if spec["version"] == 1 else "utility"
    config = spec[name]
    prefix = name + "."
    state = {k.removeprefix(prefix): weights.pop(k) for k in list(weights) if k.startswith(prefix)}
    enabled = config.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError(f"Invalid Stage 2 {name} enabled setting")
    if not enabled:
        if state:
            raise ValueError(f"Disabled {name} has unexpected weights")
        return
    if name == "correction":
        from hicod.correction import install_corrections

        modules = install_corrections(base, config)
    elif name == "utility":
        from hicod.utility import install_utilities

        modules = install_utilities(base, config)
    expected = modules.state_dict()
    if (
        not expected
        or state.keys() != expected.keys()
        or any(
            value.shape != expected[key].shape or value.dtype != expected[key].dtype or not torch.isfinite(value).all()
            for key, value in state.items()
        )
    ):
        raise ValueError(f"Stage 2 {name} weights are missing, unexpected or invalid")
    modules.load_state_dict(state, strict=True)
    modules.requires_grad_(trainable)


class LTXVideo(nn.Module):
    """Load components on demand. Call load_transformer() before collecting parameters."""

    _target: Tensor

    def __init__(
        self,
        config: str | Path = "configs/base.yaml",
        *,
        device: str | torch.device | None = None,
        precision: str | None = None,
        lora: dict | None = None,
    ) -> None:
        super().__init__()
        settings = yaml.safe_load(project_path(config).read_text())
        cfg = settings["model"]
        self.base_identity = {k: cfg[k] for k in ("backbone", "revision", "patch_size", "model_path") if k in cfg}
        self.stage2_spec: dict | None = None
        self._strategy = settings.get("training_strategy", {})
        self._video_lora = None
        if lora is not None and ("ffn_rank" in lora or "ffn_alpha" in lora):
            self._video_lora = MixedVideoLoRA.from_settings(lora)
        elif lora is not None:
            self._strategy["lora"].update(lora)
        self.model_path = project_path(cfg["model_path"])
        self.vae_path = project_path(cfg["video_vae_path"])
        self.text_path = project_path(cfg["text_encoder_path"])
        self.patchifier = VideoLatentPatchifier(cfg["patch_size"])
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[precision or cfg["precision"]]
        # Follow Module.to() even when no weights have been loaded yet.
        target = torch.empty(0, device=device or cfg["device"], dtype=dtype)
        self.register_buffer("_target", target, persistent=False)
        self.transformer: nn.Module | None = None
        self._encoder: nn.Module | None = None
        self._decoder: nn.Module | None = None
        self._gemma: LTXGemmaTextEncoder | None = None
        self._processor: EmbeddingsProcessor | None = None

    @property
    def device(self) -> torch.device:
        return self._target.device

    @cached_property
    def scale_factors(self) -> SpatioTemporalScaleFactors:
        return model_loader.read_video_scale_factors(self.vae_path)

    @cached_property
    def pipeline_paths(self) -> ModelPaths:
        """Official split-pack paths for the Dev Transformer, Gemma and video VAE."""
        from ltx_pipelines.utils.model_paths import ModelPaths

        return ModelPaths.from_split(
            transformer_path=str(self.model_path),
            text_encoder_path=str(self.text_path),
            video_vae_path=str(self.vae_path),
        )

    @cached_property
    def strategy_config(self) -> FlexibleStrategyConfig:
        """Validate the outpainting preset without building a trainer or opening data."""
        from ltx_trainer.training_strategies.flexible import FlexibleStrategyConfig

        paths = self.pipeline_paths
        source = {
            "model_path": paths.transformer(),
            "text_encoder_path": paths.text_encoder(),
            "video_vae_path": paths.video_vae(),
        }
        cfg = FlexibleStrategyConfig.model_validate({**self._strategy, "model": source})
        if self._video_lora is not None:
            cfg = cfg.model_copy(update={"lora": self._video_lora})
        return cfg

    @torch.inference_mode(False)
    def load_transformer(
        self,
        *,
        train_lora: bool = False,
        loras: tuple[LoraPathStrengthAndSDOps, ...] = (),
        adapter_path: str | Path | None = None,
        inherit_lora_rank: bool = False,
    ) -> nn.Module:
        """Choose a plain, trainable LoRA or fused model on first load. Reuse it on forward."""
        if self.transformer is not None:
            if train_lora or loras or adapter_path is not None:
                raise RuntimeError("Choose adapters before the first Transformer load")
            return self.transformer
        if (train_lora or adapter_path is not None) and loras:
            raise ValueError("Choose either a new trainable adapter or fused weights")

        strategy = None
        spec = None
        if train_lora or adapter_path is not None:
            from ltx_trainer.training_strategies.flexible import FlexibleStrategy

            cfg = self.strategy_config
            if adapter_path is not None:
                from safetensors import safe_open

                with safe_open(project_path(adapter_path), framework="pt") as f:
                    metadata = f.metadata() or {}
                spec = stage2_metadata(metadata)
                if spec and spec.get("architecture") == "hicod_oaca":
                    raise ValueError(
                        "Load OACA checkpoints with training.stage2.long_clip.load_adapter so Stage 1 can be verified"
                    )
                if spec and spec["base"] != self.base_identity:
                    raise ValueError("Stage 2 checkpoint requires the same base model")
                if inherit_lora_rank and "hicod_lora" not in metadata:
                    raise ValueError("Stage 2 requires Stage 1 LoRA metadata to inherit rank and alpha")
                if "hicod_lora" in metadata:
                    saved = read_adapter_lora(metadata["hicod_lora"])
                    if train_lora and inherit_lora_rank and cfg.lora is not None and self._video_lora is None:
                        # Direct legacy callers may inherit scalar adapters. Configured runs require an exact match.
                        expected = (
                            saved
                            if isinstance(saved, MixedVideoLoRA)
                            else cfg.lora.model_copy(update={"rank": saved.rank, "alpha": saved.alpha})
                        )
                        cfg = cfg.model_copy(update={"lora": expected})
                    if train_lora and saved != cfg.lora:
                        raise ValueError("Resume requires the same LoRA configuration")
                    cfg = cfg.model_copy(update={"lora": saved})
                elif self._video_lora is not None:
                    raise ValueError("Mixed video LoRA requires a checkpoint with explicit rank and alpha metadata")
            if cfg.training_mode != "lora" or cfg.audio is not None or cfg.quantization is not None:
                raise ValueError("Expected a video-only LoRA strategy with no quantization")
            strategy = FlexibleStrategy(cfg)

        builder = SimpleBuilder(LTXVideoOnlyModelConfigurator, (self.model_path,))
        # Select only video parameters from the shared audio/video checkpoint.
        shell = create_shell(LTXVideoOnlyModelConfigurator, {"config": builder.model_config()})
        selection = select_destinations("video", shell.persistent_metadata)
        builder = builder.with_sd_ops((LTXV_MODEL_COMFY_RENAMING_MAP, selection))
        for adapter in loras:
            builder = builder.lora((project_path(adapter.path),), adapter.strength, (adapter.sd_ops,))

        base = builder.build(device=self._target.device, dtype=self._target.dtype)
        if strategy is not None:
            # Reuse the pinned trainer's PEFT setup on the raw video module so
            # checkpoint keys match the trainer without loading a second backbone.
            base.requires_grad_(False)
            base.set_gradient_checkpointing(train_lora and strategy.config.optimizer.gradient_checkpointing)
            lora = strategy.config.lora
            self.transformer = lora.attach(base) if isinstance(lora, MixedVideoLoRA) else strategy._setup_lora(base)
            if adapter_path is not None:
                from peft import set_peft_model_state_dict
                from safetensors.torch import load_file

                weights = load_file(project_path(adapter_path))
                if spec:
                    _restore_stage2(base, spec, weights, train_lora)
                    self.stage2_spec = spec
                if weights.keys() != adapter_weights(self.transformer).keys():
                    raise ValueError("LoRA keys do not match the video Transformer")
                state = {k.removeprefix("diffusion_model."): v for k, v in weights.items()}
                set_peft_model_state_dict(base, state)
                if not all(torch.equal(v.cpu(), weights[k]) for k, v in adapter_weights(self.transformer).items()):
                    raise ValueError("Failed to restore LoRA weights exactly")
                # Both introspection and subsequent saves must see the loaded dimensions.
                self.strategy_config = cfg
                if not train_lora:
                    self.transformer.requires_grad_(False)
        else:
            self.transformer = base
        self.transformer.train(self.training)
        return self.transformer

    def release_transformer(self) -> None:
        """Make room for the VAE decoder after the last prediction."""
        self.transformer = None
        self.stage2_spec = None
        self.__dict__.pop("strategy_config", None)  # Rebuild the preset on the next load.
        cleanup_accelerator_memory(self.device)

    def release_auxiliaries(self) -> None:
        """Drop frozen VAE and Gemma components without disturbing the Transformer."""
        self._encoder = self._decoder = None
        self._gemma = self._processor = None
        cleanup_accelerator_memory(self._target.device)

    @torch.no_grad()
    def encode_video(self, video: Tensor, *, tiling_config: TilingConfig | None = None) -> Tensor:
        """Normalized RGB [B,3,F,H,W] in [-1,1] to [B,C,T,h,w]."""
        t, h, w = self.scale_factors
        if video.ndim != 5 or video.shape[1] != 3 or not video.is_floating_point():
            raise ValueError("Expected floating RGB video [B,3,F,H,W]")
        if (video.size(2) - 1) % t or video.size(3) % h or video.size(4) % w:
            raise ValueError(f"Video requires 1 + k*{t} frames and spatial multiples of {h}x{w}")
        if self._encoder is None:
            # Creating the frozen encoder must not advance the training noise RNG.
            with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                self._encoder = model_loader.load_video_vae_encoder(
                    self.vae_path, self.device, self._target.dtype
                ).requires_grad_(False)
        if tiling_config is not None:
            # The official tiled path moves each tile to the encoder device separately.
            return self._encoder.eval().tiled_encode(video, tiling_config=tiling_config)
        return self._encoder.eval()(video.to(self._target))

    @torch.no_grad()
    def decode_video(
        self,
        latent: Tensor,
        *,
        generator: torch.Generator | None = None,
        tiling_config: TilingConfig | None = None,
    ) -> Tensor:
        """Decode [B,C,T,h,w] to [B,3,F,H,W] in VAE units. Offload tiled output to CPU."""
        if self._decoder is None:
            decoder = model_loader.load_video_vae_decoder(self.vae_path, self._target.device, self._target.dtype)
            if not isinstance(decoder, nn.Module):
                raise TypeError("Expected an LTX video decoder module")
            self._decoder = decoder.requires_grad_(False)
        if tiling_config is not None:
            chunks = self._decoder.eval().tiled_decode(latent.to(self._target), tiling_config, generator=generator)
            return torch.cat([chunk.cpu() for chunk in chunks], dim=2)
        return self._decoder.eval()(latent.to(self._target), generator=generator)

    @torch.no_grad()
    def encode_text(self, prompts: str | list[str]) -> tuple[Tensor, Tensor]:
        """Return video context [B,S,D] and the connector's binary mask [B,S]."""
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts:
            raise ValueError("At least one prompt is required")
        device, dtype = self._target.device, self._target.dtype
        if self._gemma is None:
            self._gemma = model_loader.load_text_encoder(self.text_path, device, dtype).requires_grad_(False)
        hidden = self._gemma.eval().encode(prompts)
        processor = self._embeddings_processor()
        outputs = [processor.process_hidden_states(states, mask) for states, mask in hidden]
        return torch.cat([o.video_encoding for o in outputs]), torch.cat([o.attention_mask for o in outputs])

    def _embeddings_processor(self) -> EmbeddingsProcessor:
        if self._processor is None:
            self._processor = model_loader.load_embeddings_processor(
                self.pipeline_paths.embeddings_weight_paths,
                self.text_path,
                self._target.device,
                self._target.dtype,
            ).requires_grad_(False)
        return self._processor.eval()

    @torch.no_grad()
    def connect_text(self, conditions: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Run Flexible's connectors once on cached pre-connector features."""
        from ltx_core.text_encoders.gemma import convert_to_additive_mask

        features = conditions["video_prompt_embeds"].to(self._target)
        audio = conditions.get("audio_prompt_embeds")
        mask = conditions["prompt_attention_mask"].to(features.device)
        context, _, binary = self._embeddings_processor().create_embeddings(
            features,
            None if audio is None else audio.to(self._target),
            convert_to_additive_mask(mask, features.dtype),
        )
        return context, binary

    def patchify(self, latent: Tensor) -> Tensor:
        return self.patchifier.patchify(latent)

    def unpatchify(self, tokens: Tensor, shape: torch.Size) -> Tensor:
        return self.patchifier.unpatchify(tokens, VideoLatentShape.from_torch_shape(shape))

    def _place_observations(self, canvas: Tensor, observations: Sequence[Tensor], boxes: Sequence[LatentBox]) -> Tensor:
        """Fill a private canvas in place and return the observed token mask [B,N] on CPU."""
        if self.patchifier.patch_size != (1, 1, 1):
            raise ValueError("Flexible video masking requires patch_size=1")
        if canvas.ndim != 5 or not canvas.is_floating_point() or not canvas.numel():
            raise ValueError("Expected a nonempty floating latent canvas [B,C,T,H,W]")
        batch, channels, frames, height, width = canvas.shape
        if len(observations) != batch or len(boxes) != batch:
            raise ValueError("Expected one observation and latent box per sample")

        # LTX compacts denoising masks on the host. Use the same slices for values and mask.
        observed = torch.zeros((batch, 1, frames, height, width), dtype=torch.bool, device="cpu")
        for i, (crop, box) in enumerate(zip(observations, boxes, strict=True)):
            y1, x1, y2, x2 = box
            if not all(type(v) is int for v in box) or not (0 <= y1 < y2 <= height and 0 <= x1 < x2 <= width):
                raise ValueError(f"Invalid latent box for sample {i}: {box}")
            if crop.shape != (channels, frames, y2 - y1, x2 - x1) or not crop.is_floating_point():
                raise ValueError(f"Observation {i} must match [C,T,box_height,box_width]")
            region = (i, slice(None), slice(None), slice(y1, y2), slice(x1, x2))
            canvas[region] = crop
            observed[region] = True
        return self.patchify(observed).squeeze(-1)

    def spatial_training_sample(
        self,
        gt: Tensor,
        observations: Sequence[Tensor],
        boxes: Sequence[LatentBox],
        *,
        fps: float | Tensor,
        context: Tensor,
        context_mask: Tensor | None,
        timestep_sampler: TimestepSampler,
    ) -> ModalityProcessingResult:
        """Prepare Flexible video inputs, velocity targets and a generated-only loss mask."""
        from ltx_trainer.training_strategies.flexible.conditioning import (
            process_modality,
        )
        from ltx_trainer.training_strategies.flexible.config import MaskConditionConfig

        video = self.strategy_config.video
        if video is None or not video.is_generated or len(video.conditions) != 1:
            raise ValueError("Expected generated video with a single observation mask")
        condition = video.conditions[0]
        if not isinstance(condition, MaskConditionConfig) or condition.probability != 1:
            raise ValueError("Spatial observations require a mask with probability 1")

        # Flexible restores clean tokens from its input. Replace the observed GT before noising.
        canvas = gt.clone()
        observed = self._place_observations(canvas, observations, boxes)
        frames, height, width = canvas.shape[2:]
        batch = {
            "video_latents": {
                "latents": canvas,
                "num_frames": frames,
                "height": height,
                "width": width,
                "fps": fps,
            },
            "conditions": {
                "video_prompt_embeds": context,
                "prompt_attention_mask": context_mask,
            },
            condition.mask_dir: {"mask": observed.to(canvas.device)},
        }
        result = process_modality(video, batch, "video", timestep_sampler, None, self.scale_factors)
        assert result is not None
        return result

    def spatial_state(
        self,
        observations: Sequence[Tensor],
        boxes: Sequence[LatentBox],
        *,
        canvas_size: tuple[int, int],
        fps: float | Tensor,
        frame_ids: Tensor | None = None,
    ) -> LatentState:
        """Build a GT-free LTX state on a latent (height, width) canvas before adding noise."""
        if not len(observations) or observations[0].ndim != 4:
            raise ValueError("Expected observation latents [C,T,h,w]")
        first = observations[0]
        canvas = first.new_zeros((len(observations), *first.shape[:2], *canvas_size))
        observed = self._place_observations(canvas, observations, boxes)
        denoise_mask = DenoiseMask((~observed).unsqueeze(-1).float()).compact(canvas.device)
        positions, keyframes = self.positions(canvas, fps, frame_ids=frame_ids)
        clean = self.patchify(canvas)
        return LatentState(
            latent=clean.clone(),
            clean_latent=clean,
            denoise_mask=denoise_mask,
            positions=positions,
            keyframes_mask=keyframes,
        )

    def positions(
        self, latent: Tensor, fps: float | Tensor, *, frame_ids: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return RoPE bounds [B,3,N,2] and first-frame flags [B,N,1].

        fps is scalar or per video [B]. frame_ids are original latent indices [T] or [B,T].
        """
        shape = VideoLatentShape.from_torch_shape(latent.shape)
        bounds = self.patchifier.get_patch_grid_bounds(shape, latent.device)
        if frame_ids is not None:
            if frame_ids.shape not in ((shape.frames,), (shape.batch, shape.frames)):
                raise ValueError("frame_ids must have shape [T] or [B,T]")
            if frame_ids.dtype not in (torch.int32, torch.int64) or (frame_ids < 0).any():
                raise ValueError("frame_ids must be nonnegative integers")
            # Replace temporal bounds before the causal VAE correction, even if frame 0 is absent.
            bounds = bounds.clone()
            ids = frame_ids.to(bounds)
            temporal = bounds[:, 0].view(shape.batch, shape.frames, -1, 2)
            temporal.copy_(torch.stack((ids, ids + 1), -1).unsqueeze(-2))
        keyframes = (bounds[:, 0, :, :1] == 0).float()
        return positions_from_bounds(bounds, self.scale_factors, fps), keyframes

    def sigmas(self, steps: int, latent: Tensor) -> Tensor:
        """Use the official token-count shift on an unpatchified latent."""
        if steps < 1 or latent.ndim != 5:
            raise ValueError("Expected positive steps and a [B,C,T,h,w] latent")
        return LTX2Scheduler().execute(steps=steps, latent=latent, stretch=steps > 1).to(latent.device)

    def forward(
        self,
        tokens: Tensor,
        *,
        context: Tensor,
        sigma: Tensor | float,
        positions: Tensor,
        keyframes_mask: Tensor,
        context_mask: Tensor | None = None,
        timesteps: Tensor | TokenTimesteps | None = None,
        transformer_fn: Callable[[nn.Module, Modality], Tensor] | None = None,
    ) -> Tensor:
        """Predict [B,N,C] velocity, optionally passing the loaded net and prepared video to a custom forward."""
        batch, count, _ = tokens.shape
        device = self._target.device
        if positions.shape != (batch, 3, count, 2) or keyframes_mask.shape != (
            batch,
            count,
            1,
        ):
            raise ValueError("Position bounds and keyframe flags must match the video tokens")
        if context.ndim != 3 or context.size(0) != batch:
            raise ValueError("Expected one text context per video")
        if context_mask is not None and context_mask.shape != context.shape[:2]:
            raise ValueError("Expected a binary text mask [B,S]")
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=device)
        if sigma.ndim > 1 or sigma.numel() not in (1, batch):
            raise ValueError("Expected scalar sigma or one sigma per video")
        sigma = sigma.expand(batch)
        if timesteps is None:
            timesteps = TokenTimesteps(sigma[:, None])
        elif isinstance(timesteps, Tensor):
            timesteps = TokenTimesteps(timesteps)
        values, indices = timesteps.values, timesteps.indices
        if indices is None:
            if values.shape not in ((batch, 1), (batch, count), (batch, count, 1)):
                raise ValueError("Expected [B,1], [B,N] or [B,N,1] timesteps")
        elif values.ndim != 2 or values.size(0) != batch or indices.shape != (batch, count):
            raise ValueError("Expected a [B,K] timestep table and [B,N] indices")
        elif indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("Timestep indices must be integers")
        video = Modality(
            latent=tokens.to(self._target),
            context=context.to(self._target),
            context_mask=None if context_mask is None else context_mask.to(device=device, dtype=torch.long),
            sigma=sigma,
            timesteps=TokenTimesteps(
                values.to(device=device, dtype=torch.float32),
                None if indices is None else indices.to(device=device, dtype=torch.long),
                timesteps.zero_index,
            ),
            positions=positions.to(device=device, dtype=torch.float32),
            keyframes_mask=keyframes_mask.to(device),
        )
        net = self.load_transformer()
        if transformer_fn is not None:
            return transformer_fn(net, video)
        velocity, _ = net(video=video, audio=None, perturbations=None)
        return velocity
