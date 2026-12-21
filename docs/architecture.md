# HiCoD architecture

The common architecture lives in [hicod/](../hicod/). A training stage chooses
which frames and noise levels to use. An inference schedule chooses when to
insert frames and blend window predictions. Both use the same token layout
and prediction function.

The dependency runs from training and inference through HiCoD to
[`models.ltx`](../models/ltx.py). The LTX wrapper can run on its own.
The video self-attention operation is scoped to each OACA forward and its
checkpoint replay. Stage 1 and baseline allocate no context modules or cache.

| Read in order | Responsibility |
| --- | --- |
| [memory.py](../hicod/memory.py) | RGB observation bank and global nearest-Active references |
| [context.py](../hicod/context.py) | Centered reference sets and shared Temporal Focal Transformer |
| [oaca.py](../hicod/oaca.py) | Per-block readout and projections, bounded inference cache |
| [dit.py](../hicod/dit.py) | Joint input, native and OACA video forwards, Active velocities |
| [attention.py](../hicod/attention.py) | One joint softmax across all Active tokens |
| [denoising.py](../hicod/denoising.py) | Training pairs, observed-cell restoration and Euler updates |
| [schedule.py](../hicod/schedule.py) | Birth depths, sigma trajectories and window boundaries |

## Observation context and joint attention

Stage 1 packs 16 independently observed crops and target slices in chronological
order. The source IDs align RGB and GT. Local ranks 0–15 include the first
cell and keyframe flag at local zero. Each generated frame has its own
timestep. The optional validation isolation probe partitions self-attention
by frame after RoPE in every block. See [Stage 1](training.md#stage-1).

Stage 2 uses the same Active canvas and local ranks. The centered context uses
global times. A non-Active observation belongs to the nearest adjacent Active,
including both on a tie. Windows restrict the owners after global assignment.
At every video block the current hidden state reads the owner's entire valid
space-time map. The resulting token-aligned value residual enters the source
side of native joint attention. QKV also contributes a per-head score before
the same softmax. See the [equations and training contract](stage2.md).

The sampler predicts each window from the same state. It blends velocities
before updating the complete Active set once. When there are no references
or OACA is disabled, the current state continues along the native path.

### V1 checkpoint compatibility

Independent V1 checkpoints with metadata versions 1–3 retain their packed
attention, legacy clock, [Utility](../hicod/utility.py) and
[correction](../hicod/correction.py) support. V2 Stage 2 version 4 is rejected.
V3 identifies the architecture by `hicod_oaca` and a separate schema version.
The equal-cycle schedule retains the name `v2` for Stage 1 compatibility.

## Inference

Supply your own video in `inputs/` and set the prompt in YAML or with
`--prompt`. The example assumes you have trained an adapter. Omit
`--checkpoint` to use the base model with the default configuration.

```bash
python infer.py --config configs/inference.yaml \
    --input inputs/sample.mp4 \
    --checkpoint outputs/checkpoints/adapter.safetensors \
    --output outputs/sample_outpaint.mp4
```

[inference.yaml](../configs/inference.yaml) controls the prompt, negative prompt,
guidance, steps, output FPS and seed. See `python infer.py --help`
for per-run overrides. FPS sets playback speed and temporal positions without
resampling. Set it to `null` to retain an integer source rate. For fractional
input rates choose an integer output FPS for the LTX MP4 writer.
Set `checkpoint: null` to run the base
model without an adapter. Only RGB input is needed. The default resizes the
observation to 1024×576 and extends it to the right on a 1280×576 canvas.
Set `observation_size` to `null` to keep the source size or specify
`[height, width]`. Set `outpaint_direction` to `right`, `left`, `top`,
`bottom` or `center`. An explicit `observation_position: [x, y]` overrides
the direction. The dimensions and origin must align with the VAE grid (32 px).

With `frames: null` the full clip is processed in a single denoising sequence.
A positive frame count selects a prefix. The causal VAE requires 1 + 8k frames.
The default `pad` mode repeats the last frame only as needed and removes the
padding after decoding. The `trim` option drops the unaligned tail.
The YAML file next to the MP4 records the frame adjustment and run settings.
The default `baseline` processes the entire spatiotemporal grid in each forward pass.

The sampler restores clean observed tokens at each step. VAE decoding can
still change pixels. Enable `composite_observation_rgb` to paste the observed
RGB frames after decoding and before lossy MP4 encoding. Output is video-only.

## Hierarchical inference

```bash
python infer.py --config configs/inference.yaml --pipeline hierarchical \
    --input inputs/sample.mp4 --output outputs/hicod.mp4
```

This uses the same RGB input, optional LoRA checkpoint, prompt and CFG options.
An empty prompt uses the text encoder's empty-string embedding. Configure
`hierarchical` in the same YAML. Keep `max_active_frames` equal to
`window_size` (16 by default). The stride is the window size minus
`window_overlap` (4). Pairwise blending allows overlap from zero to half
the window size.

Starting at the smallest depth D that fits one window, the sampler halves
the temporal stride every S steps (`insertion_interval`, default 8). Each
new frame starts from Gaussian noise outside the observation. Its sigma
falls by 1/30 per moving update. At `waiting_step` W (default 24), earlier
frames pause at sigma 0.2. The last insertion reaches W at D × S + W, then
all frames complete 30 − W updates together. The global end is D × S + 30.
Use `--insertion-interval` and `--waiting-step` to vary these choices.
Setting S to zero activates the entire timeline immediately. The schedule uses a
chronological random draw so each ID gets the same noise across ablations.
The text prompt uses a fixed sigma of 0.5.

All windows read the same state. Their velocities are blended linearly in
FP32 before one Euler update per active frame. The DiT runs in BF16 by
default. For clips longer than 128 aligned frames, the LTX VAE uses
overlapping temporal tiles on the full video timeline. Global latent state
and RGB buffers still grow with clip length. The output YAML reports global
steps, window predictions and DiT forward calls including CFG separately.

## Video model

Import `LTXVideo` from `models.ltx` at the repository root. Components load on
first use. The default is the unmodified video-only Dev model. Choose any
adapters before the first Transformer call and before collecting parameters.
The Transformer follows PyTorch train/eval and gradient modes. The VAE and
text encoder are frozen. Call `model.release_auxiliaries()` after encoding to
free their weights before loading the Transformer. Use `model.cpu()` to offload
all resident modules.

```python
from models.ltx import LTXVideo

model = LTXVideo()
context, mask = model.encode_text(prompts)
latent = model.encode_video(rgb)
model.release_auxiliaries()

positions, keyframes = model.positions(latent, fps)
velocity = model(
    model.patchify(latent),
    sigma=sigma,
    positions=positions,
    keyframes_mask=keyframes,
    context=context,
    context_mask=mask,
)
velocity_grid = model.unpatchify(velocity, latent.shape)
```

- `rgb` is floating RGB in [-1, 1] with shape [B, 3, F, H, W]. The VAE
  returns [B, C, T, h, w]. Use `decode_video(latent, generator=...)` for
  continuous latent grids.
- `positions(latent, fps, frame_ids=...)` accepts original latent indices
  [T] or [B, T] in the same order as the supplied frames. Bounds use seconds
  and pixels. Forward also accepts explicit [B, 3, N, 2] bounds with independent
  time, height and width intervals and [B, N, 1] keyframe flags. LTX applies
  3D RoPE internally.
- `sigma` is scalar or [B]. Optional `timesteps` accepts [B, N], [B, N, 1]
  or LTX `TokenTimesteps`. Omit it to use each sample's sigma for every token.
  Pass unscaled values. `sigmas(steps, latent)` uses the LTX-2 scheduler.
- Git excludes local weights, datasets, caches, checkpoints and outputs.

## Official outpainting interfaces

`model.pipeline_paths` exposes the three component paths as a split
`ltx-pipelines` ModelPaths object. `model.strategy_config` combines them with
the model-side settings from [video_outpainting_lora.yaml][preset] and returns
a validated `FlexibleStrategyConfig`. HiCoD uses the per-sample `mask`
condition with probability 1. The `mask_dir` value names an in-memory batch
entry in the adapter below. The training loader constructs masks from boxes.

Choose one of these calls on a fresh model.

```python
# Attach a new trainable adapter to the frozen video Transformer.
net = LTXVideo().load_transformer(train_lora=True)
```

```python
# Apply an explicitly supplied trainer checkpoint when building the model.
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps

adapter = LoraPathStrengthAndSDOps(adapter_path, 1.0, LTXV_LORA_COMFY_RENAMING_MAP)
model = LTXVideo().eval()
net = model.load_transformer(loras=(adapter,))
```

Both calls return the native Transformer or its PEFT wrapper, callable with
`video=modality, audio=None, perturbations=None`. Use that inner module for
trainer checkpoints so the keys keep the official `diffusion_model.` prefix.
The baseline uses the pinned [FlexibleStrategy][strategy] scalar LoRA setup
at rank and alpha 32. Stage 1 uses the video-only backbone
with [per-module PEFT patterns](../models/lora.py). Video self-attention, FFN and
the shared video AdaLN projection use 128/128. Text cross-attention uses 64/64. The checkpoint stores both patterns and
the full list of projection suffixes in `hicod_lora`. On restoration HiCoD
checks the matched layers, dimensions and weights before the first pass.
Stage 2 restores this adapter once and freezes it along with the backbone.
Only the OACA weights are included in its model file.

## Spatial observation conditioning

Supply one independently encoded RGB crop latent `[C,T,h,w]` and one
observed box per sample, in batch order. Boxes are half-open
`(y1, x1, y2, x2)` integer coordinates on the full **latent** grid.
Each box spans all supplied frames. [CachedDataset](../training/data.py)
generates the boxes and [encode_observations](../training/observation.py) supplies the crop latents.

```python
sample = model.spatial_training_sample(
    gt, observations, boxes, fps=fps, context=context,
    context_mask=mask, timestep_sampler=timestep_sampler,
)
video = sample.modality
```

`gt` has shape `[B,C,T,H,W]`. HiCoD replaces the observed cells in a
private copy before calling [Flexible training][conditioning]
`process_modality`. This ensures that LTX restores clean tokens from the
independently encoded crops. Use post-connector text features, as returned
by `encode_text()`. Pass the caller's LTX timestep sampler. Use
`compute_modality_loss(pred, sample.targets, sample.loss_mask)` from the
same module for generated tokens only.

```python
from ltx_pipelines.utils.helpers import post_process_latent, timesteps_from_mask

state = model.spatial_state(observations, boxes, canvas_size=(H, W), fps=fps)
denoise = state.denoise_mask.tensor
timesteps = timesteps_from_mask(denoise, sigma)
# For a proposed token update [B,N,C], restore every observed token.
updated = post_process_latent(candidate, denoise, state.clean_latent)
```

`spatial_state` needs no GT. It returns an LTX `LatentState` with zeros in
the generation region, ready for `ltx_core.components.noisers.GaussianNoiser`.
The denoising mask is 1 for generated tokens and 0 for observations.
Both paths keep observed tokens at timestep zero and use a single full-canvas
sequence with original positions and unrestricted self-attention.

## Migration

| Earlier name | Current entry point |
| --- | --- |
| `python -m training.train` | `python train.py` |
| `python -m inference.infer` | `python infer.py` |
| `models.dit`, `models.joint_attention` | `hicod.dit`, `hicod.attention` |
| `models.observation_memory` | `hicod.memory` |
| `training.train` | `training.trainer` |
| `training.sampling` | `training.stage2.sampling` |
| `training.joint` | `training.objective` and [stage-specific inputs](training.md#joint-training) |
| `inference.infer` | `inference.pipeline` and `inference.baseline` |
| `inference.joint` | `inference.hierarchical` and `hicod.denoising.step_active` |

Existing `models.ltx` and `training.data` paths remain available to data preparation jobs.
For Stage 2, pass `observation_context` to `hicod.dit.prepare_joint_input` and use `predict_joint`.
The upstream wrapper no longer accepts the HiCoD-specific `joint` and `backend` arguments.

## Development guidelines and paths

All project paths in code, YAML, CLI arguments and saved settings are relative
to the HiCoD repository root. Use `models.ltx.project_path` for resolution.
Do not use the process working directory, absolute paths, paths escaping the
root or another research checkout. Run the examples from the repository root.
To launch elsewhere, first make the checkout importable, for example by running
`export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"` from the root before
changing directories. Moving the whole project preserves the configured paths.

Keep test artifacts in isolated subdirectories of `outputs/`. Git excludes local model
weights, original media in `dataset/`, the training cache, inference inputs,
checkpoints, logs and generated media. Use the pinned LTX packages without
modifying their source.

## Conditioning references

- The upstream `spatial_crop` example defines one rectangle in pixels.
  HiCoD builds the equivalent mask for each sample with the video patchifier.
- The [In-Outpainting IC-LoRA][card] uses LTX-2.3, reference video and a
  binary mask. The generic [IC-LoRA pipeline][ic] prepares reference tokens
  and optional attention strengths through [iclora_utils.py][helpers].
  Its distilled stages and pretrained adapters are reference material only.

[preset]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/configs/video_outpainting_lora.yaml
[strategy]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/src/ltx_trainer/training_strategies/flexible/strategy.py
[conditioning]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/src/ltx_trainer/training_strategies/flexible/conditioning.py
[card]: https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting
[ic]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-pipelines/src/ltx_pipelines/ic_lora.py
[helpers]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-pipelines/src/ltx_pipelines/iclora_utils.py
