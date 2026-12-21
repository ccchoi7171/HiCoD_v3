# HiCoD V3

HiCoD expands the visible part of a video on a larger canvas with LTX-2.5
22B Dev. Stage 1 jointly denoises Active frames at different noise levels.
Stage 2 freezes this model and learns Observation-Anchored Cooperative
Attention (OACA). Each Active reads its own RGB-derived space-time context.
All Active tokens then share one video self-attention distribution.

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
python -m inference.budget --frames 129 --canvas 256 128 --observation 128 128 --prompts 1
python -m training.monitor --experiment outputs/v3
```

With the [four data directories](docs/training.md#datasets) populated, run
`python train.py --stage stage1 --check-data` or
`python train.py --stage stage2 --check-data`. Keep regression suites, verification scripts and
generated artifacts outside the checkout. Run all verification in an isolated
environment with read-only source, data and model mounts, a private temporary
directory and a separate writable output directory.

## Run hierarchical inference

Set `SRC` to an input video and select a checkpoint that exists in this
checkout. Each command writes an MP4 and the corresponding YAML run record.
The default canvas is 1280×576 with a 1024×576 observation on the left.
Use a clip longer than 121 frames to exercise the observation context branch.

```bash
SRC=inputs/sample.mp4
S1=outputs/v3/stage1/best.safetensors
V=outputs/v3/stage2/v_only/best.safetensors
Q=outputs/v3/stage2/qkv/best.safetensors
python infer.py --input "$SRC" --checkpoint "$S1" --output outputs/v3/stage1.mp4
python infer.py --input "$SRC" --checkpoint "$V" --oaca-mode v_only --output outputs/v3/v_only.mp4
python infer.py --input "$SRC" --checkpoint "$Q" --oaca-mode qkv --output outputs/v3/qkv.mp4
```

[Inference settings](configs/inference.yaml) use a single hierarchical
sampler. An OACA checkpoint names its frozen Stage 1 dependency and records
its SHA-256. Pass `--stage1-adapter` if the identical file has moved.
`--disable-oaca` runs a matched Stage 1 comparison with the loaded adapter.

## Training entry points

| Stage | Configuration | Trained parameters | Default run directory |
| --- | --- | --- | --- |
| Mixed-noise joint denoising | [stage1.yaml](configs/stage1.yaml) | Mixed-rank video LoRA | `outputs/v3/stage1` |
| OACA V-only | [stage2.yaml](configs/stage2.yaml) | Context encoder, local readouts and ΔV | `outputs/v3/stage2/v_only` |
| OACA QKV | [stage2.yaml](configs/stage2.yaml) with `--oaca-mode qkv` | V-only modules plus context Q and K projections | `outputs/v3/stage2/qkv` |

`train.py` requires an explicit `--stage stage1` or `--stage stage2`.
Without a verification action, either selection performs optimizer updates.
See [training and resume](docs/training.md) and the [OACA guide](docs/stage2.md)
before starting a run. The Stage 2 dataset and sampling policy are provisional.

## Source map

| Directory | Responsibility |
| --- | --- |
| [configs](configs/) | Backbone files, both stages and the hierarchical sampler |
| [hicod](hicod/) | Joint token layout, denoising, schedule, temporal ownership, context encoder and attention |
| [models](models/) | LTX video components, Stage 1 LoRA, OACA checkpoint identity and loading |
| [training](training/) | Shared inventory, data I/O, crops, objectives, runtime, validation, rendering and monitoring |
| [training/stage1](training/stage1/) | Fixed mixed-noise draw preparation, training and evaluation |
| [training/stage2](training/stage2/) | OACA sampling, losses, training and paired evaluation |
| [inference](inference/) | Video pipeline, hierarchical denoising and token budget |

Keep local weights, videos, cached tensors, checkpoints and generated media
out of Git. Paths in YAML and CLI arguments are project-relative.
