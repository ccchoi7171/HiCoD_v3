# HiCoD V3

HiCoD expands the visible part of a video on a larger canvas with LTX-2.5
22B Dev. Stage 1 jointly denoises Active frames at different noise levels.
Stage 2 inherits the Stage 1 adapter as Cooperative LoRA. Each video block
first updates one context state per eligible Active from the visible RGB
observations. Observation-Anchored Cooperative Attention (OACA) then
delivers that information to all Actives through one joint attention.
After a Context-only warm-up, both LoRA roles learn together.

The DiT keeps Stage 1's chronological Active ranks for temporal RoPE.
Both OACA modes place each observation [relative to its owning Active](docs/stage2.md#relative-observation-time).
New Stage 2 runs use `next_active`. Each owner can read real visible crops
through the adjacent Active on either side, including at D0. New runs keep
the center and distance-one crops at full resolution and double the spatial
pooling kernel at distances 2, 4, 8, 16, 32 and subsequent powers of two.
Each observation keeps its original time. The physical
depth gap is one unit of signed relative time. Overlapping windows reuse
the full layout's coordinates. Existing checkpoints select `midpoint`
when they have no saved reference policy.

[Stage 2 and checkpoint guide](docs/stage2.md) · [Architecture](docs/architecture.md) · [Training and data](docs/training.md)

## Model setup

[configs/base.yaml](configs/base.yaml) defines the model revision, BF16 precision,
CUDA device, patch size and paths relative to the repository root.
Use an isolated Python 3.12 environment with a compatible PyTorch build.
[requirements.txt](requirements.txt) pins `ltx-core`, `ltx-trainer` and
`ltx-pipelines` (all version 1.6.3) to Lightricks/LTX-2 commit
[`c3a7efb18256cba2d76cc32f5b47811d7c9ad642`](https://github.com/Lightricks/LTX-2/tree/c3a7efb18256cba2d76cc32f5b47811d7c9ad642).
The model revision in YAML identifies the separate weights release.

Use the following files from [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/tree/69ecadd4932572caf956135d41cbcdbd697aa442).
Place all three files directly in `models/` and keep their original filenames.

| Component | Source path |
| --- | --- |
| Transformer | `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors` |
| Video VAE | `vae/ltx-2.5-video-vae-bf16.safetensors` |
| Gemma 4 12B with projection | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` |

Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Check V3 before GPU training

Activate the project Python environment and run these commands from the
repository root on Linux with Bubblewrap (`bwrap`). The first command checks
the three mandatory invariants. The second runs the entire CPU suite.

```bash
bash tests/run.sh --critical
bash tests/run.sh
```

1. **Zero initialization** must preserve the native Stage 1 velocity in
   V-only and QKV, with a nonempty context. V-only must match exactly.
   QKV allows absolute SDPA rounding error up to 2e-6 in FP32 and 0.02 in BF16.
2. **Observation isolation** must keep the bank and predictions unchanged
   when hidden RGB or generated-region GT changes at fixed pure noise.
   Changing a visible reference must affect the prediction.
3. **Depth transitions** must update observation IDs and relative times at
   each owner and preserve overlapping window coordinates. At D0,
   `next_active` reads real neighbors and `midpoint` uses native attention.

Both commands exit nonzero on a failure, skipped check or missing mandatory
test. Use the exit code as a precondition for expensive runs. Training
commands remain independent.

The [runner](tests/run.sh) exposes Python sources and YAML files read-only,
uses a private temporary filesystem and disables GPU and network access.
The tests use Python `unittest`, small real LTX transformer blocks, synthetic
inputs and temporary checkpoints. They require no dataset or pretrained
weights. They do not measure 22B memory use, throughput or video quality.

| Test | Coverage |
| --- | --- |
| [Stage 1](tests/test_stage1.py) | Training split, reference outputs, rank-based RoPE, continuous noise and gradients on all 16 Actives |
| [OACA](tests/test_oaca.py) | Zero initialization, joint attention equations and numerical gradients |
| [Context](tests/test_context.py) | Per-time pooling, partial cells, causal coordinates and owner isolation |
| [Temporal](tests/test_temporal.py) | Global depth layouts, boundaries, relative times and cache validity |
| [Gradients](tests/test_gradients.py) | Role routing, last-block FFN, gate and LoRA gradients with activation checkpointing |
| [Memory residual supervision](tests/test_mrs.py) | Paired Full/Center local reads, sparse token targets, first-read gradients, dropout RNG and FM equivalence |
| [Memory correction direction](training/losses/README.md) | Final velocity corrections per Active, selective gradient routing and a fixed-weight gradient diagnostic |
| [Observation](tests/test_observation.py) | RGB cropping, GT isolation, visibility and generation masks |
| [Stage 2 cache](tests/test_stage2_cache.py) | Three distinct full-timeline masks per Long, archived paired masks, matching GT and text |
| [Observation cache writer](tests/test_observation_writer.py) | RGB crop encoding, valid temporal anchors and per-slot resume |
| [Stage 2 inputs](tests/test_stage2_source.py) | Original-ID gathers, GT isolation and equality with dense inference at an active QKV window |
| [Checkpoint](tests/test_checkpoint.py) | LoRA and OACA save, load, resume, RNG and incompatible metadata |
| [Inference](tests/test_inference.py) | Midpoint insertion, per-latent LTX and linear updates, fixed completed frames and overlap blending |
| [Sampling](tests/test_sampling.py) | Deep timelines, warm-up eligibility, FM sign and mask |
| [Optimizer](tests/test_optimizer.py) | Phase transitions, sparse AdamW and two-process update normalization |
| [CLI](tests/test_cli.py) | Verification routing, architecture settings and invalid combinations |
| [Metrics](tests/test_metrics.py) | Stage 2 monitoring and generated-region evaluation |

## Verify the checkout

Run commands from the project root. These commands inspect the CLI, exercise
the two samplers and calculate the hierarchical token budget without loading
weights or starting training.

```bash
python train.py --help
python infer.py --help
python train.py --stage stage1 --simulate 100
python train.py --stage stage2 --simulate 100
python train.py --stage stage2 --oaca-mode qkv --simulate 100
python train.py --stage stage2 --memory-query-blocks 5 --simulate 100
python -m inference.budget --frames 129 --canvas 256 128 --observation 128 128 --prompts 1
python -m training.monitor --experiment outputs/v3
```

Stage 1 draws [continuous noise levels](docs/training.md#stage-1-noise)
with 50% hierarchical, 40% shared and 10% independent samples. Each of the
16 Actives contributes to the loss on its generated region. Run
`python train.py --stage stage1 --simulate 35000` for one epoch's worth of
synthetic draws, including per-mode sigma counts and hierarchy sizes.

The default [training split](docs/training.md#datasets) keeps all 20,000 Short
and 3,000 Long originals in train. Stage 1 draws from both subsets.
[Stage 2](docs/stage2.md#draws-loss-and-updates) uses three full observation
timelines per Long original, each with a different spatial mask. Each original
contributes one full-range draw, three intermediate draws and two D0 draws.
All six have disjoint Active frame IDs. Each 3,000-draw round visits every original
once and mixes all six temporal roles. A full traversal uses 9,000 cached crops
for 18,000 draws, including the first 100 Context-only updates.
Use `python train.py --stage stage2 --simulate 18000` to inspect both phases
on synthetic lengths. Both stages skip validation and save
`last.safetensors` and numbered checkpoints.

Run `python train.py --stage stage1 --check-data` on the four Stage 1 data directories.
Run `python train.py --stage stage2 --check-data` with the
[source manifest](docs/stage2.md#source-cache), GT and text caches populated.
Stage 1 defaults to RGB observations for Short and Long. Stage 2 defaults to cached
Long observations. The [input-source options](docs/training.md#choosing-the-observation-source)
select RGB or latent per subset and bind the corresponding cache manifest. Keep reusable V3 architecture
tests in [tests/](tests/). Keep ad hoc scripts, logs and generated artifacts
outside the checkout. Run data and model checks in isolation with read-only
inputs and separate writable output directories.

## Run hierarchical inference

Set `SRC` to an input video and select a checkpoint that exists in this
checkout. Each command writes an MP4 and the corresponding YAML run record.
The default output canvas is 1280×576. A 1920×1080 input fits into a
1024×576 observation on the left. Smaller sources keep their native size
unless you pass an explicit `--observation-size HEIGHT WIDTH`.
With `next_active`, even a 121-frame clip can exercise the D0 memory path.
A `midpoint` checkpoint needs an insertion depth with inactive observations.

```bash
SRC=inputs/sample.mp4
S1=outputs/v3/stage1/last.safetensors
V=outputs/v3/stage2/v_only_next_active/last.safetensors
Q=outputs/v3/stage2/qkv_mcd_next_active/last.safetensors
python infer.py --input "$SRC" --checkpoint "$S1" --output outputs/v3/stage1.mp4
python infer.py --input "$SRC" --checkpoint "$V" --oaca-mode v_only --output outputs/v3/v_only.mp4
python infer.py --input "$SRC" --checkpoint "$Q" --oaca-mode qkv --output outputs/v3/qkv.mp4
```

The [spatial planner](inference/spatial.py) limits the working canvas to
720 spatial tokens per Active latent frame by default. For a 1920×1080
observation in a 3840×2160 output, the model processes a 1152×640 canvas.
After decoding, the writer restores the requested output size and composites
the original observation at its requested pixel coordinates. Inspect the
budget first or choose a lower limit with `--max-canvas-tokens`.

```bash
python -m inference.budget --stage stage1 --frames 129 --canvas 3840 2160 --observation 1920 1080 --max-canvas-tokens 720
python infer.py --input "$SRC" --checkpoint "$S1" --canvas-width 3840 --canvas-height 2160 \
  --observation-size 1080 1920 --max-canvas-tokens 720 --output outputs/v3/large.mp4
```

[Inference settings](configs/inference.yaml) use a single hierarchical
sampler. Each latent receives 30 consecutive updates from its insertion.
Standalone Stage 1 uses the LTX curve and Stage 2 uses a linear curve.
Finished latents stay visible at zero sigma while newer latents finish.
`--insertion-interval` defaults to 8 and can be changed without retraining.
A Stage 2 checkpoint includes its current Cooperative adapter. Use
`--disable-oaca` for the adapted Cooperative baseline. Use
`--original-stage1 --stage1-adapter "$S1"` for a matched comparison
with the original weights. Both use the saved Stage 2 clock. Only the
original comparison needs that verified Stage 1 file. Stage 1 retains
its checkpoint format. Shared-block Stage 2 uses `hicod_oaca_shared`
schema 3 and rejects older Stage 2 architectures.

## Training entry points

| Stage | Configuration | Trained parameters | Default run directory |
| --- | --- | --- | --- |
| Mixed-noise joint denoising | [stage1.yaml](configs/stage1.yaml) | Mixed-rank video LoRA | `outputs/v3/stage1` |
| OACA V-only, FM only | `--oaca-mode v_only --loss-mode fm` | Context LoRA and layer gates, then Cooperative LoRA as well | `outputs/v3/stage2/v_only_next_active` |
| OACA QKV, FM only | `--oaca-mode qkv --loss-mode fm` | Context LoRA, gates and score projections, then Cooperative LoRA | `outputs/v3/stage2/qkv_next_active` |
| OACA QKV, FM + MRS | `--oaca-mode qkv --loss-mode fm_mrs --mrs-weight 0.1` | QKV roles and one training-only token projection | `outputs/v3/stage2/qkv_mrs_next_active` |
| OACA QKV, FM + MCD (default) | [stage2.yaml](configs/stage2.yaml), MCD weight 0.005 | FM on all enabled roles, MCD on OACA | `outputs/v3/stage2/qkv_mcd_next_active` |

`train.py` requires an explicit `--stage stage1` or `--stage stage2`.
Without a verification action, either selection performs optimizer updates.
See [training and resume](docs/training.md) and the [OACA guide](docs/stage2.md)
before starting a run.

## Source map

| Directory | Responsibility |
| --- | --- |
| [configs](configs/) | Backbone files, both stages and the hierarchical sampler |
| [hicod](hicod/) | Joint token layout, denoising, schedule, temporal ownership, pooled observations and shared-block attention |
| [models](models/) | LTX video components, Stage 1 LoRA, OACA checkpoint identity and loading |
| [training](training/) | Shared inventory, data I/O, crops, objectives, runtime, validation, rendering and monitoring |
| [training/stage1](training/stage1/) | Fixed mixed-noise draw preparation, training and evaluation |
| [training/stage2](training/stage2/) | OACA sampling, masked flow matching, two-phase optimization and paired evaluation |
| [training/losses](training/losses/README.md) | FM, MRS, MCD, gradient diagnostics and checkpoint compatibility |
| [inference](inference/) | Video pipeline, hierarchical denoising and token budget |
| [tests](tests/) | Isolated CPU checks for V3 before GPU training |

Keep local weights, videos, cached tensors, checkpoints and generated media
out of Git. Paths in YAML and CLI arguments are project-relative.
