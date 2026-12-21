# Training and data

Run from the root containing [train.py](../train.py). Choose `--stage stage1`
or `--stage stage2`. The YAML for that stage supplies the defaults. The
[Stage 2 guide](stage2.md) covers both OACA modes and the dependency on
the trained Stage 1 adapter.

## Datasets

[The inventory](../training/index.py) joins four files by subset and ID.
The two subsets are `121f` for Short and `longvideos` for Long. All paths
are relative to the checkout. The default catalog expects 20,000 Short
and 3,000 Long originals.

| Path | Contents |
| --- | --- |
| `dataset/videos/<subset>/<id>.mp4` | 768×768 RGB video at 24 fps |
| `dataset/captions/<subset>/<id>.json` | Nonempty `combined_caption_english` |
| `cache/videos/<subset>/<id>.pt` | BF16 target latents of shape [128,T,24,24] and video metadata |
| `cache/captions/<subset>/<id>.pt` | Prompt features and a left-padded attention mask |

The loader uses the union of IDs and groups related clips before selecting
eligible records. Set `data.manifest` to a project-relative JSONL to supply
a fixed catalog with source, subset, ID, optional frame count and hashes.
The file paths in each row do not override the roots in YAML.
`data.groups` can supply group overrides. The default validation fraction
is 1%. Set `data.validation_ids` and `data.test_ids` to files with one
`subset/id` per line for explicit holdouts. All clips in a group follow
that group's assignment. Test payloads stay outside training and validation.

## Preflight

```bash
python train.py --stage stage1 --simulate 100
python train.py --stage stage2 --simulate 100
python train.py --stage stage1 --check-data
python train.py --stage stage2 --check-data
```

Simulation requires neither data nor weights. The inventory check examines
the file set and reads a bounded sample of payloads. With `--allow-partial`,
verification can use complete records from an incomplete transfer. Repeat
`--sample SUBSET/ID` to restrict payload reads while retaining the full
population for split assignment. Dry runs require train IDs, and validation
requires validation IDs. These selectors are disabled for optimizer runs.

```bash
python train.py --stage stage1 --dry-run
python train.py --stage stage2 --dry-run --stage1-adapter outputs/v3/stage1/best.safetensors
python train.py --stage stage2 --dry-run --oaca-mode qkv --stage1-adapter outputs/v3/stage1/best.safetensors
```

A dry run checks one training original per available subset by default.
It performs backward on eligible draws without constructing an optimizer or
saving a checkpoint. A Short-only OACA probe cannot test context gradients.

## Stage 1

[Stage 1](../configs/stage1.yaml) trains [mixed-rank video LoRA](../models/lora.py)
with zero adapter dropout. The original DiT, prompt AdaLN, timestep embedding
MLP, scale-shift tables, VAE and text encoder stay frozen.

| Projection | Rank and alpha | Layers in the 22B video branch |
| --- | --- | --- |
| Video self-attention Q, K, V and output | 128 / 128 | 192 |
| Text cross-attention Q, K, V and output | 64 / 64 | 192 |
| `adaln_single.linear` | 128 / 128 | 1 |
| `ff.net.0.proj` and `ff.net.2` | 128 / 128 | 96 |

### One draw

1. [Sampling](../training/stage1/sampling.py) shuffles one draw per Short
   and three per Long each epoch. Short uses all 16 latents. For Long, the
   valid length is T = 1 + floor((F − 1) / 8). Select an integer stride s
   from 2 through floor((T − 1) / 15) with mass proportional to 1/s. The
   three repeats use successive thirds of that distribution. Choose the
   start uniformly from 0 through T − 1 − 15s.
2. The [mask](../training/masking.py) spans all 16 frames. Draw a target
   generated area between 25% and 75% and round to a feasible area on
   the 32-pixel grid. Long repeats resample colliding boxes deterministically.
3. [Active preparation](../training/stage1/active.py) gathers only the
   selected target latents from a memory map. Decode visible RGB crops
   with causal history and encode them independently. The DiT sees local
   ranks 0 through 15 with a keyframe flag at local zero.
4. The [shared schedule](../hicod/schedule.py) selects a virtual hierarchical
   state with probability 0.50, a uniform level with probability 0.30 or
   independent levels with probability 0.20. Each noise element is an
   independent standard normal draw. Prompt sigma is 0.5.
5. One joint forward predicts velocities for the whole window. The masked
   loss averages squared errors over generated cells on moving frames.
   Waiting frames participate in attention. The optional `waiting_loss`
   setting `include` also scores paused positive-sigma frames. Zero-sigma
   targets always stay outside the loss.

### Training and validation

The following commands perform optimizer updates. Choose either a new run
in an empty directory or a resume from its matching state.

```bash
python train.py --stage stage1 --config configs/stage1.yaml
python train.py --stage stage1 --resume outputs/v3/stage1/last.safetensors
```

The default Stage 1 run uses five epochs, AdamW, weight decay 0.01, norm
clipping 1.0, caption dropout 0.1 and a linear learning rate from 1e-4 to
1e-5. The default serial batch is one BF16 example per device per forward
with gradient checkpointing and four accumulated draws. One CPU worker
can prefetch the next draw. A torchrun launch partitions the common order
across ranks. The last partial group uses its actual global sample count.

These commands evaluate without an optimizer.

```bash
python train.py --stage stage1 --validate --resume outputs/v3/stage1/best.safetensors
python train.py --stage stage1 --validate --resume outputs/v3/stage1/best.safetensors --diagnose --inference-steps 4
```

Every held-out original has a fixed grid, mask and Gaussian noise. The
score averages the three mode losses with the configured probabilities.
`--diagnose` compares joint prediction with isolated frames at the same
positions and timesteps. The optional sparse Euler probe reports latent
MSE and temporal change error per original second.

## Run directories and recovery

| File | Purpose |
| --- | --- |
| `config.yaml`, `split.json` | Resolved settings and source-group assignments |
| `train.jsonl` | Training, checkpoints, validation and render events |
| `sample_NNNNNNNNN.*`, `epoch_NNN.*` | Numbered matching adapter and optimizer state |
| `last.safetensors`, `last.pt` | Latest safe update boundary for in-place resume |
| `best.safetensors`, `best.pt` | Best completed validation score |
| `validation/epoch_NNN/metrics.json` | Recoverable validation and render status |

`--short-limit` and `--long-limit` cap the training pool per subset.
`--validation-limit` caps held-out originals per subset. Zero uses the full
corresponding split. The first completed update group crossing each
`--save-every-samples` boundary writes a numbered pair. Validation runs at
the configured epoch interval and at the final epoch. A pending validation
is resolved before the next update. Resume checks the matching run ID,
data fingerprint, configuration and cursor. To branch from a numbered
checkpoint, choose a separate empty `--output-dir` under `outputs/`.

Fresh OACA training checks the Stage 1 `split.json` beside its adapter.
Preserve the pair, configuration, split and validation records when moving
a run. Select a mode and follow the [Stage 2 commands](stage2.md#commands).
Checkpoints for V-only and QKV use distinct directories and parameter sets.

With `render_validation: true`, Stage 1 renders Short validation samples
and Stage 2 writes each subset in its own subdirectory. An epoch summary
records the outcomes. The default `render_on_error: stop` stops at a
render failure. The explicit `skip` policy permits recoverable failures.

## Monitoring

```bash
python -m training.monitor --experiment outputs/v3
python -m training.monitor --experiment outputs/v3/stage2/qkv
```

The monitor discovers Stage 1 and the two Stage 2 mode directories.
For a custom output, pass the run directory with its saved configuration.
Use `--watch --pid PID --gpu 0` for live resource sampling. On Stage 2 the
ETA follows consumed draws. Successful optimizer updates and groups with
no applicable context are reported separately.
