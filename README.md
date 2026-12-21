# HiCoD V3

HiCoD expands the visible part of a video on a larger canvas with LTX-2.5
22B Dev. Stage 1 jointly denoises Active frames at different noise levels.
Stage 2 freezes this model and learns Observation-Anchored Cooperative
Attention (OACA). Each Active reads its own RGB-derived space-time context.
All Active tokens then share one video self-attention distribution.

[Stage 2 and checkpoint guide](docs/stage2.md) · [Architecture](docs/architecture.md) · [Training and data](docs/training.md)

| Task | Entry point | Status |
| --- | --- | --- |
| Hierarchical video outpainting | [infer.py](infer.py) with `--pipeline hierarchical` | Inference pipeline |
| LTX outpainting baseline | [infer.py](infer.py) or [train.py](train.py) | Inference and single-device LoRA training |
| HiCoD Stage 1 | [train.py](train.py) with `--stage stage1` | 16-Active Short + Long joint LoRA training and fixed validation |
| HiCoD Stage 2 | [train.py](train.py) with `--stage stage2` | OACA training, validation and resume in `v_only` or `qkv` mode |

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

## Quick start

Place a video at `inputs/sample.mp4` and run from the repository root.
The default canvas is 1280×576 with a 1024×576 observation on the left.
Both commands use the base weights and produce a video and a YAML run record.
An OACA checkpoint enables Stage 2 in the hierarchical pipeline.

```bash
python infer.py --pipeline hierarchical --input inputs/sample.mp4 --output outputs/hicod.mp4
python infer.py --pipeline baseline --input inputs/sample.mp4 --output outputs/baseline.mp4
```

Set the prompt with `--prompt` and optionally supply a trained LoRA using
`--checkpoint`. See [inference settings](configs/inference.yaml) and the
[window schedule](docs/architecture.md#hierarchical-inference) for more options.

## Training

Place matching MP4 and JSON files in `dataset/videos/<split>/` and
`dataset/captions/<split>/`. Put their GT latents and text features in
`cache/videos/<split>/` and `cache/captions/<split>/`, respectively.
See the [data guide](docs/training.md#datasets). The baseline encodes a fresh
RGB observation crop at each visit. The default run takes five optimizer steps.

```bash
python train.py --config configs/train.yaml
```

Changing `--dataset` switches the baseline source clips.
[Stage 1](docs/training.md#stage-1) uses both subsets. Its default
[configuration](configs/stage1.yaml) reads the four directories above
directly. When [moving a checkout](docs/training.md#moving-a-checkout),
verify the data before starting a run. These checks make no optimizer updates.

```bash
python train.py --stage stage1 --check-data
python train.py --stage stage1 --simulate 35000
python train.py --stage stage1 --dry-run
```

[Stage 2](docs/stage2.md) uses the same data and a frozen Stage 1 adapter.
The [preset](configs/stage2.yaml) selects `v_only`. Use a separate checkpoint for
`qkv`. A dry run checks the backward path on applicable draws without updating weights.

```bash
python train.py --stage stage2 --check-data
python train.py --stage stage2 --simulate 35000
python train.py --stage stage2 --dry-run --stage1-adapter outputs/v2/stage1/best.safetensors
python train.py --stage stage2 --dry-run --stage1-adapter outputs/v2/stage1/best.safetensors --oaca-mode qkv
```

Run `python -m inference.budget` to inspect window, context and attention counts.
The [isolated memorization preset](docs/overfit.md) only runs Stage 1.

## Code map

| Location | Responsibility |
| --- | --- |
| [models/](models/) | Upstream LTX integration and local pretrained weights |
| [hicod/](hicod/) | Shared [observation bank](hicod/memory.py), [encoder](hicod/context.py), [OACA](hicod/oaca.py), [DiT](hicod/dit.py), [attention](hicod/attention.py) and [denoising](hicod/denoising.py) |
| [training/](training/) | RGB crops, masks, training objectives, baseline and both HiCoD stages |
| [inference/](inference/) | Video I/O, baseline sampler and hierarchical schedule |
| [configs/](configs/) | Backbone and run settings |

All media, weights and run paths are repository-relative. Keep test outputs and temporary
experiments in separate ignored directories under `outputs/`. See the [migration notes](docs/architecture.md#migration)
for older imports and commands.
