# Training and data

Run from the root containing [train.py](../train.py). Choose `--stage stage1`
or `--stage stage2`. The YAML for that stage supplies the defaults. The
[Stage 2 guide](stage2.md) covers both OACA modes, initialization from Stage 1,
the two optimizer phases and self-contained Stage 2 checkpoints.

## Datasets

The [Stage 1 inventory](../training/index.py) joins four files by subset and ID.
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
`data.groups` can supply group overrides.

Stage 1 uses Short and Long. The [Stage 2 sampler](stage2.md#draws-loss-and-updates)
uses Long exclusively. Its [source manifest](stage2.md#source-cache) associates three
full-time observed crops with each original's existing GT and caption embedding.
Each draw reads the shared GT, caption embedding and one of the three crops. Fresh initialization checks
shared original IDs and groups against the split saved beside the Stage 1 adapter.
`data.validation_fraction` defaults to zero, including when the index
receives no fraction. Leave `data.validation_ids` and `data.test_ids` unset
for this catalog. With no validation split, training skips evaluation,
rendering and best-checkpoint selection. Use `last.safetensors` for inference
and Stage 2 initialization.

For a catalog that includes separate evaluation data, explicit ID files
list one `subset/id` per line. All clips from a source group share its
assignment. Test payloads stay outside training and validation.

### Choosing the observation source

| Training population | Default | Per-subset override |
| --- | --- | --- |
| Stage 1 Short (`121f`) | RGB | `--short-input-source rgb\|latent` |
| Stage 1 Long (`longvideos`) | RGB | `--long-input-source rgb\|latent` |
| Stage 2 Long (`disjoint_full`) | Cached observation latent | `--long-input-source rgb\|latent` |

Set the same choices in `data.input_source` under `121f` and `longvideos`.
`--input-source` sets the mode for the stage's training populations. A subset-specific
option overrides it. In both modes the clean target and the caption embedding come
from their existing caches. The input-source choice controls the cropped observation.
In latent mode the training reader loads the required original latent IDs from the
chosen crop. RGB rendering of validation videos still requires the original MP4.

Stage 1 Long uses the existing sparse temporal RGB encoder in RGB mode and gathers
the same Active IDs from a full-timeline encoding in latent mode. The two encodings
can differ because the causal VAE sees different temporal context. Short uses a
single 121-frame encoding in both modes.

The Short bundle contains exactly three spatial crops of each 121-frame original.
Training epochs 1, 2 and 3 use slots 0, 1 and 2 respectively. Later epochs cycle
through the same three slots. Numeric validation uses slot 0. The writer samples
the existing Stage 1 mask rule for each epoch and redraws identical rectangles within
an original. Each file contains its 16 valid observation latents. The writer decodes
each original once and places its three crops in `shards/epoch_01`, `shards/epoch_02`
and `shards/epoch_03`. Each directory holds 20,000 files when the bundle is complete.
The manifest binds the three files to their original and GT. Use the cache producer's
seed and mask settings for matched RGB comparisons.

```bash
# Build the Short source cache from the RGB inventory on a CUDA host.
python -m training.stage2.cache_observations --subset 121f \
  --catalog /path/to/short/catalog.json --output-root /path/to/short-bundle

# Check Stage 1 with cached Short and the default RGB Long.
python train.py --stage stage1 --check-data --short-input-source latent \
  --short-source-manifest /path/to/short-bundle/manifest.jsonl

# Check both Stage 1 populations from cache, including on a cache-only server.
python train.py --stage stage1 --check-data --input-source latent \
  --short-source-manifest /path/to/short-bundle/manifest.jsonl \
  --long-source-manifest /path/to/long-bundle/manifest.jsonl

# Check Stage 2 using Long RGB and the default six-draw schedule.
python train.py --stage stage2 --check-data --long-input-source rgb
```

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
python train.py --stage stage2 --dry-run --loss-mode fm_mrs --mrs-weight 0.1
python train.py --stage stage2 --dry-run --loss-mode fm
python train.py --stage stage2 --dry-run --loss-mode fm_mcd --diagnose-mcd-gradients joint_finetuning
```

A dry run checks one training original per available subset by default.
It performs backward on eligible draws without constructing an optimizer or
saving a checkpoint. Stage 2 requires a Long draw with a noncentral
observation and checks the gate gradient plus the score gradient in QKV.
These Stage 2 commands use QKV and `outputs/v3/stage1/last.safetensors`.
The MRS probe also checks the projection gradient on eligible draws. The
MCD diagnostic compares five fixed weights on the same sample and parameters.
See the [loss and gradient guide](../training/losses/README.md).
The default Stage 2 probe checks a Full, Middle and late D0 draw, each from a
different cached mask. Validation keeps one fixed draw per held-out original.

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
   and five per Long each epoch. Short uses all 16 latents. For Long, the
   valid length is T = 1 + floor((F − 1) / 8). Select an integer stride s
   from 2 through floor((T − 1) / 15) with mass proportional to 1/s. The
   five draws cover five equal-probability intervals of that distribution.
   An independent permutation assigns the five relative start intervals
   within each stride's valid range, 0 through T − 1 − 15s. The sampler
   assigns the most constrained windows first and avoids repeated start
   indices whenever possible. The video ID, epoch and seed reproduce the
   same selections in any read order. Strides can repeat.
2. The [mask](../training/masking.py) spans all 16 frames. Draw a target
   generated area between 25% and 75% and round to a feasible area on
   the 32-pixel grid. Long repeats resample colliding boxes deterministically.
3. [Active preparation](../training/stage1/active.py) gathers only the
   selected target latents from a memory map. Decode visible RGB crops
   with causal history and encode them independently. The DiT sees local
   ranks 0 through 15 with a keyframe flag at local zero.
4. The [Stage 1 sampler](../training/stage1/noise.py) assigns one positive
   sigma to each Active using a separate random stream keyed by seed, epoch,
   subset, video and repeat. Each noise element is an independent standard
   normal draw. Prompt sigma is 0.5.
5. One joint forward predicts velocities for the whole window. The masked
   loss averages squared errors over generated cells on all 16 Actives.
   Observation cells remain clean and excluded from the target.

### Stage 1 noise

| Mode | Default probability | One draw |
| --- | ---: | --- |
| Hierarchical | 0.50 | Draw 2 to 5 midpoint groups uniformly. Each group shares a denoising time. |
| Uniform | 0.40 | All Actives share one time, including high-noise initialization and late refinement. |
| Independent | 0.10 | Each Active draws its own continuous sigma uniformly in (0, 1]. |

Hierarchical and Uniform use the [LTX curve](../hicod/schedule.py).
Build the 30-step table once with the pipeline's default token shift.
Set its first entry to exactly 1 to remove float32 rounding. Interpolate
linearly between adjacent entries, including the final interval down to 0.
The newest group or the shared window starts from pure noise with probability
1/30. Otherwise its progress is uniform on [0, 1). This spends roughly 63%
of those draws at sigma ≥ 0.8. The terminal zero is reserved for inference.

For a hierarchical draw, sample the oldest progress uniformly between the
newest progress and 1. Space the other groups evenly across this span in
solver time. The gap changes between draws. Map groups onto chronological
Active ranks by midpoint insertion. A four-group example in order from
oldest A to newest D has the pattern `A D C D B D C D` repeated twice.
The 16-frame window can start at different phases of the hierarchy. Source
stride controls which video frames are selected independently of these times.

Stage 1 training has no insertion interval K or waiting threshold W.
One forward samples a state of the denoising process. During standalone
inference K defaults to 8. A completed frame remains available as context
at zero sigma. Stage 1 training uses only positive sigmas for generated
regions, so it never conditions on an exact clean ground-truth completion.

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

With the full catalog, one epoch draws 20,000 Short and 15,000 Long examples.
On one GPU this gives 8,750 optimizer updates per epoch and 43,750 over five
epochs at the default effective batch of four. Start a new run after changing
the split, repeat count or noise distribution. Stage 1 resume signature
version 6 includes the mode probabilities and LTX knots. Earlier K/W
training cursors cannot resume under this policy. Existing Stage 1 adapter
weights keep their original format for inference and Stage 2 initialization.

The following evaluation commands require a configured validation split.
They stop before model loading when the split is empty.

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
| `best.safetensors`, `best.pt` | Best completed score, only for runs with validation |
| `validation/epoch_NNN/metrics.json` | Validation and render status when enabled |

`--short-limit` and `--long-limit` cap the training pool per subset.
`--validation-limit` caps held-out originals per subset. Zero uses the full
corresponding split. The first completed update group crossing each
`--save-every-samples` boundary writes a numbered pair. If a validation split
exists, evaluation runs at the configured interval and at the final epoch.
A pending validation is resolved before the next update. Resume checks the matching run ID,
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
python -m training.monitor --experiment outputs/v3/stage2/qkv_mcd_next_active
```

The experiment overview discovers the default `stage2/qkv_mcd_next_active` run and
other Stage 1 and Stage 2 runs present alongside it. Legacy experiments
retain their Stage 1, V-only and QKV FM comparison slots.
For a custom output, pass the run directory with its saved configuration.
Use `--watch --pid PID --gpu 0` for live resource sampling. On Stage 2 the
ETA follows consumed draws. Successful optimizer updates and groups with
no eligible draws are reported separately. Native draws become eligible
for Cooperative updates after the Context warm-up.

For MRS, `gradients.mrs` records the projection's gradient norm from profiled
updates. `total_loss_per_sample` and `fm_loss_per_sample` summarize logged
trainable draws. `mrs_loss_per_sample` reports the unweighted residual loss
on eligible draws and their total supervised-token count. `loss` retains
the per-update training objective.

For MCD, `paired_memory_per_sample` summarizes the observed Center and Full
errors on eligible owners, the size and alignment of their corrections, and
the fraction of those owners improved. `fm_loss_per_sample` still includes
all trainable draws. A negative `mcd_loss_per_sample` describes alignment.
Read it together with absolute Full FM and the paired Center − Full gain.
