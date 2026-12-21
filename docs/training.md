# Training and data

## Datasets

The baseline selects `dataset: 121f` or `dataset: longvideos` in [train.yaml](../configs/train.yaml).
[Stage 1](#stage-1) uses both subsets in [stage1.yaml](../configs/stage1.yaml).
Use the same filename stem for each sample in all four directories. Both
splits use 768×768 RGB at 24 fps. The planned dataset contains 20,000 clips
of 121 frames in `121f` and 3,000 variable-length clips in `longvideos`.
The loader also accepts smaller matched sets, including held-out validation data.

| Path | Contents |
| --- | --- |
| `dataset/videos/<split>/<id>.mp4` | RGB source with the same framing and time origin as the GT |
| `dataset/captions/<split>/<id>.json` | Source caption used to produce the text features |
| `cache/videos/<split>/<id>.pt` | GT `latents` [128,T,24,24], `num_frames`, `height`, `width`, `fps` |
| `cache/captions/<split>/<id>.pt` | Pre-connector video and audio prompt features plus binary prompt attention mask |

The loaders check the four ID sets at startup and read pre-connector text
features from the PT cache. Stage 1 also checks the source caption on each visit. Regenerate the matching
caption cache whenever the text changes.

The training canvas side is set by `spatial_mask.canvas_size` in pixels.
The LTX Video VAE downsamples each spatial axis by 32. At 768×768 the
121-frame target is `[128,16,24,24]`, with 576 tokens per latent frame
and 9,216 active tokens for the complete clip. The loader checks the RGB
size, GT tensor and latent metadata against this grid. Use GT encoded
from the matching RGB source. Incompatible spatial caches are rejected.

## Moving a checkout

Paths in YAML, CLI options and saved run records start at the directory
containing `train.py`. Keep both `121f` and `longvideos` under each of the
four roots above. Copy these directories and the three model files listed in
[model setup](../README.md#model-setup) alongside the code. Git excludes these
local files. Both HiCoD stages can train from this layout without the caption preparation
tree, an external NAS mount or a separate inventory file.

For a resumed run, also copy its output directory, preserving file sizes and
modification times (for example with `rsync -a`). Keep the project-relative
layout unchanged. Recreate the Python environment, then run
`python train.py --stage stage1 --check-data` from the new root. When invoking
the script from another directory, only the path to the script itself changes.

## Dynamic observation encoding

The shared sampler uses the `spatial_mask` section of the selected configuration. Directions describe the generated sides of the canvas.

| Generated sides | Probability per type | Symmetric draws |
| --- | ---: | ---: |
| Left, Right, Top, Bottom | 10% | — |
| Top-Left, Top-Right, Bottom-Left, Bottom-Right | 5% | — |
| Left-Right, Top-Bottom | 15% | 50% |
| All Directions | 10% | 75% |

Each training visit samples the mask type, then a uniform generated area
target. In the baseline, the ten single and two-sided types use 30–75% with at least 32 px
per selected side. All Directions uses 50–75% with at least 64 px on
each of the four sides. The sampler chooses the nearest feasible area
on the 24×24 grid, keeping the actual ratio within the type's range.
A single observed rectangle spans all Active and observation frames.

Opposing margins in symmetric draws differ by
at most one cell per axis. Asymmetric draws independently target 30–70% of
each paired axis's total extension for its left or top margin. Both shares
remain in range and at least one paired axis differs by more than one cell.
At equal area, paired sides minimize the summed absolute split errors.
The sampler breaks ties randomly. The boolean `generation_mask` is true
outside the observation box, with shape [24,24] per sample.

The baseline sampler keys each mask by seed, split, epoch, sample ID and
global draw position so that worker prefetch and distributed padding preserve
replay on resume. Direct dataset reads advance a local counter.
The loader converts exclusive xyxy boxes to internal yxyx bounds. Workers
return only the observed RGB crop alongside the cached targets and text.
The main process reuses the frozen VAE to encode each crop independently.
Observation latents and mask metadata stay in memory.

The baseline samples up to `long_window` latent frames per long video
(default 16). In a mixed-length batch the shortest valid clip sets the length.
A partial final group is excluded. The loader seeks to the causal history
(up to 27 preceding latent intervals for the pinned encoder) and drops those
outputs after encoding. The original latent IDs determine position bounds
and the L0 flag. Memory-mapped long GT records require PyTorch's zip format.
Use a common text length within a batch.

## Baseline LoRA training

```bash
python train.py --config configs/train.yaml
```

[train.yaml](../configs/train.yaml) defaults to five AdamW steps at batch size
one. Edit it for learning rate, weight decay, gradient accumulation, clipping,
workers, interval, seed and output paths. Configure LoRA targets, rank, alpha,
dropout, gradient checkpointing and timestep sampling in [base.yaml](../configs/base.yaml).
Each generated token in a video uses the same sampled sigma. The official
masked flow loss is a temporary baseline. The JSONL log records loss, pre-clip
gradient norm, a LoRA B matrix update, time and CUDA peak allocated memory.
Step timing includes loading each batch, forward, backward and the optimizer.
It excludes model setup, validation and checkpoint writes.
Use `python train.py --help` for per-run overrides.

The latest save writes `outputs/checkpoints/adapter.safetensors` with LTX
adapter keys and LoRA metadata, plus `adapter.pt` for optimizer, step, sample
order and RNG state. Keep the matching pair together for resume. The total
step count includes completed steps. Resume restores the optimizer settings.
For example, continue a five-step run through step ten and measure a fixed
validation batch at step ten.

```bash
python train.py --config configs/train.yaml \
    --resume outputs/checkpoints/adapter.safetensors --steps 10 --validate-every 10
```

Set `validation_root` to a project-relative directory containing the same
`dataset/` and `cache/` layout for held-out validation. When null, validation
uses a training batch for diagnostics. Validation always uses epoch -1 for
its fixed masks and temporal windows. Resume requires the same split, IDs,
mask settings, window, seed, batch size, accumulation and process count. Checkpoints from
the old fixed-observation loader have a different data specification.

## Joint training

The two stage modules prepare one video per call. Both use the same
[denoising equations](../hicod/denoising.py), [DiT](../hicod/dit.py) and
[masked loss](../training/objective.py). Stage 1 supplies its own sampling policy.
The baseline CLI runs its own single-sigma objective.

### Stage 1

Use [stage1.yaml](../configs/stage1.yaml) for dataset roots, the split,
sampling and optimization. The [base preset](../configs/base.yaml) supplies
the frozen LTX-2.5 backbone and gradient checkpointing. Both HiCoD stages
apply zero-dropout [mixed video LoRA](../models/lora.py).

| Projection | Rank / alpha | Layers in the 22B video branch |
| --- | --- | --- |
| `attn1.{to_q,to_k,to_v,to_out.0}` | 128/128 | 192 |
| `attn2.{to_q,to_k,to_v,to_out.0}` | 64/64 | 192 |
| `adaln_single.linear` | 128/128 | 1 |
| `ff.net.0.proj`, `ff.net.2` | 128/128 | 96 |

The prompt AdaLN, timestep embedding MLP, scale-shift tables, original
weights, VAE and text encoder stay frozen. Audio modules are excluded.
All paths are relative to the project root. See also the isolated
[75-Short/25-Long overfit test](overfit.md).

#### Shared command-line overrides

The Stage 1 and Stage 2 YAML files are the source of defaults. A command-line
option replaces the corresponding value only when that option is present;
omitted options retain the loaded YAML value. `--min-learning-rate` writes
`final_learning_rate`. `--short-per-long` writes
`sampling.short_per_long`, and the LoRA family options only apply to Stage 1.
Both stages accept the following controls.

```text
--epochs --learning-rate --min-learning-rate
--batch-size --gradient-accumulation-steps
--gradient-checkpointing / --no-gradient-checkpointing
--save-every-samples --validate-every-epochs --validation-limit
--render-on-error {stop,skip} --render-timeout SECONDS
--short-limit --long-limit --seed --output-dir --resume
```

`batch_size` is a serial group of video draws per device, not a tensor batch:
each video still has its own forward. The effective update group is
`batch_size * gradient_accumulation_steps * world_size` for Stage 1 and
`batch_size * gradient_accumulation_steps` for single-process Stage 2. A
partial epoch tail is averaged by its actual trainable count. Stage 2 excludes bypass draws from that count. `short_limit` and
`long_limit` deterministically cap the original training pool per subset;
zero uses the complete pool. `validation_limit` is also per subset and zero
uses every held-out original. Validation runs every
`validate_every_epochs` epochs and always runs at the final epoch.

Stage 1 additionally accepts `--long-repeats`, the LoRA rank, alpha and
dropout options and the existing single-stage validation `--inference-steps`.
The 16-Active and minimum Long-stride invariants remain guarded.
Stage 2 takes `--short-per-long`, `--oaca-mode` and `--[no-]oaca-ablation`.
Initialize from `--stage1-adapter` or resume with `--resume`. A relocated
Stage 1 dependency can also be supplied on resume if its SHA-256 matches.
See [Stage 2](stage2.md) for the checkpoint and validation contracts.

#### Preflight and splits

```bash
python train.py --stage stage1 --config configs/stage1.yaml --check-data
python train.py --stage stage1 --simulate 35000
python train.py --stage stage1 --dry-run
python train.py --stage stage1 --validate --validation-limit 1
```

The first command inventories names and file status, then checks payloads for
up to five fixed samples per subset plus known Long length boundaries, an
aligned example and a 2,880-frame example when available. The payload check
tests GT, caption, condition, video metadata and the first decoded RGB frame.
Training checks each selected item as it reads it. The simulator cycles
through representative lengths with 20 Short and 9 Long draws per cycle. Both checks
run without model weights. A dry run checks one training sample per available
subset by default, runs backward, clears gradients and exits without creating
an optimizer. Verification does not write experiment files.

Stage 1 discovers IDs from the union of the configured filenames and checks
all four artifacts for each ID. It expects 20,000 Short and 3,000 Long IDs.
OpenVidHD and Sekai2 filenames include the original video ID. Short UUIDs
identify SpatialVID-HQ clips. Their original video groups may be unknown.
Long frame counts come from MP4 headers when absent from metadata.

During migration, add `--allow-partial` to inspect complete quartets. Only
`--staging` selects the preparation layout and its `job/inventory.jsonl`.
Repeat `--sample SUBSET/ID` to check named files while using the full ID list
for splitting. Dry runs and validation require train and validation IDs
respectively. The audit skips test payloads. Training rejects all three flags.

Set `data.manifest` to an optional project-relative JSONL for a fixed
population during a partial transfer. This supplies subset, ID, source,
frame counts and available hashes. Its media paths never choose files.
The optional `data.groups` JSONL accepts `subset`, `id`, `group` and an
optional `source` per override. Source groups and matching hashes, when
supplied, join related clips before splitting.

The fixed seed selects about 1% per source for validation. To use an existing
holdout, set `validation_ids` or `test_ids` to a text file containing one
`subset/id` per line. Entire groups follow each holdout ID. Test data stays
out of training and validation. The current separate legacy RGB holdouts lack
the other three artifacts. Use the 768px split for comparable FM scores.
With the full set of recognized filenames, the default split matches the
preparation catalog. For incomplete or unknown file populations without a
manifest, a hash threshold gives a provisional validation split. A fully
missing quartet can only be counted from the expected totals in that case.

#### One draw

1. The [runner](../training/stage1/runner.py) shuffles one draw per Short
   and three per Long training clip each epoch. Each draw uses a deterministic
   key containing seed, epoch, subset, ID and repeat. Short uses all 16
   latents from a 121-frame clip. For Long, T = 1 + floor((F−1)/8).
   Draw stride s in [2, floor((T−1)/15)] with mass proportional to 1/s.
   The three repeats sample successive thirds of this CDF. Draw the start
   uniformly in [0, T−1−15s] inclusive. An empty interval raises an error.
2. One mask spans all 16 frames. For a Long clip, each repeat reconstructs
   earlier boxes from the draw key and resamples collisions on the final
   32px grid. This works in any execution order, including after resume.
   Draw the generated area uniformly in 25–75% and round to a feasible area
   within that range. The 64px four-sided minimum raises the attainable
   lower bound to 30.56% for symmetric and 37.5% for asymmetric draws.
3. [Active preparation](../training/stage1/active.py) memory-maps BF16 GT and
   gathers original latent IDs. It crops the observed RGB before frozen VAE
   encoding. Overlapping intervals share decoding. Disjoint intervals retain
   up to 27 preceding latent periods of causal history each. The encoder
   discards warm-up outputs and incomplete end groups. A 2,880-frame RGB
   clip contributes 360 latents through RGB frame 2,872, zero-based.
4. The packed bank holds only the 16 RGB observations. Source IDs select
   the data. The Stage 1 DiT always receives local temporal ranks 0–15,
   with the causal first-frame cell and keyframe flag at local zero.
   No memory tokens, reference maps, correction modules or Utility losses
   participate. Stage 2 uses the same local time origin.
5. The [shared clock](../hicod/schedule.py) selects a scheduled state (50%),
   one uniform level shared by all frames (30%) or independent levels (20%).
   Scheduled draws use full 16-Active windows of a virtual hierarchical video.
   The other two modes sample positive integer levels in units of 1/30.
   Each epsilon element is an independent standard normal draw.
6. On generated cells, `z = (1 − sigma) * GT + sigma * epsilon` and
   `target = epsilon − GT` use FP32. Observed cells take the RGB-derived
   encoding and timestep zero. A single joint forward uses a compact FP32
   timestep table, indexed per token. LTX multiplies it by 1,000 before
   AdaLN. Text uses the hierarchical prompt sigma 0.5. The frozen connector
   consumes the cached mask including left padding. An empty prompt is
   encoded once before loading the DiT when dropout is enabled.
7. The pinned Flexible loss is the sum of squared velocity errors over
   generated tokens of moving frames divided by their count times 128 channels, averaged
   over samples. No extra scheduler weighting or padding is applied.
   Samples without generated tokens are invalid.

#### Training, resume and evaluation

After the preflight passes, start a new run in an empty directory under
`outputs/`. The following commands perform real updates.

```bash
python train.py --stage stage1 --config configs/stage1.yaml
python train.py --stage stage1 --resume outputs/v2/stage1/last.safetensors
```

Each GPU processes one BF16 joint example per forward. The default serial
batch is one and AdamW uses weight decay 0.01, norm clipping 1.0 and four
accumulated examples per GPU.
Caption dropout is 0.1. One CPU worker can prepare the next draw within
an update. Set `cpu_prefetch: false` to reduce peak host memory.

For W processes launched by torchrun, each update partitions up to 4W
consecutive examples from a shared epoch permutation. Sum gradients across
ranks before clipping and average over the actual global count, including
the last partial group. With the defaults, each epoch has
ceil((N_short + 3 N_long)/(4W)) updates. The scheduler horizon is computed
from the selected training pool, effective update group and configured epoch
count. The default LR decays linearly from 1e-4 to 1e-5 over five epochs;
`--learning-rate`, `--min-learning-rate`, `--epochs`, the pool limits and
batch controls therefore define a new horizon together. Resume verifies the
saved cursor and scheduler against that configuration.

Every 5,000 global training examples, the first completed update crossing
the threshold writes `sample_NNNNNNNNN.safetensors` and a matching `.pt`.
The name records the actual count. Both stages retain numbered epoch pairs
and refresh `last` before scheduled validation. Rank zero completes the
fixed FM evaluation and updates `best` for an improved score before any
optional video renders. Stage 1 minimizes validation FM loss. Validation
contributes zero training examples and zero updates. Use `--save-every-samples` to specify
the interval in samples. Stage 2 also counts samples. Only the baseline uses `--save-every`.

Resume in place from `last.safetensors`. To branch from another saved
adapter, choose an empty `--output-dir` under `outputs/`. Keep its matching
`.pt` for AdamW, linear scheduler, step, completed sample count, zero-based
epoch and cursor, per-rank RNG, validation history and data/configuration
fingerprints. The paired files share a run ID. Preserve the matching
`validation/epoch_NNN/metrics.json` when moving a run. It records the
current score and whether video rendering is pending, so the optimizer
snapshot only has to be written once. A missing or stale result causes
the pending evaluation to run again before the next update, including on
the final epoch. Earlier completed snapshots with no pending flag retain
their original resume behavior. Stage 1 inference needs only the adapter. Fresh Stage 2 training also
checks the adjacent `split.json` against the selected originals.

Rendering is disabled in production by default. When enabled,
`--render-on-error stop` stops on the first failed video. The
[overfit experiment](overfit.md) defaults to `skip`. The decoder timeout
defaults to 600 seconds per video. Both controls can change on resume.
They leave the FM evaluation, validation roster and training draws unchanged.

`split.json` stores subset, ID, source group and split. Resume and validation
compare project-relative filenames, sizes and modification times. Each
read also checks the in-session ctime and inode. An advisory lock protects
the output directory. `train.jsonl` records applied and next LR, draw
details, timing and peak allocated memory at the logging interval.

```bash
python train.py --stage stage1 --validate --resume outputs/v2/stage1/best.safetensors
python train.py --stage stage1 --validate --resume outputs/v2/stage1/best.safetensors \
    --validation-limit 2 --diagnose --inference-steps 4
```

Validation without an adapter evaluates the base model. The limit is per
subset, with zero selecting all. New Stage 1 adapters carry validation keys,
file signatures and a draw-policy digest. Verification rejects changed files
or settings. An explicit smaller evaluation can select a subset of the saved
keys. Check that `validation_signature` matches before comparing results.
Older adapters without validation metadata report `checkpoint_bound=false`.

Each held-out video uses a fixed grid, mask and Gaussian noise. Evaluate
the three mixed-noise modes with caption dropout disabled. The primary score uses
the configured mode weights (0.50 scheduled, 0.30 uniform, 0.20 independent)
and averages over originals. Diagnostic groups include phase, insertion
interval, waiting threshold and noise level. The optional
`waiting_loss: include` scores positive-sigma paused frames as well.
All configurations exclude zero-sigma targets.

`--diagnose` blocks peer self-attention in every layer while preserving
positions and timesteps. Positive `error_reduction` means the joint velocity
is closer to GT. Prediction change alone cannot establish improvement.
The optional Euler probe starts from pure noise and reports generated-cell
latent MSE and temporal change error per original second. It is conditional,
without CFG, memory, hierarchical insertion or pixel decoding.

### Stage 2

See [Observation-Anchored Cooperative Attention](stage2.md) for the shared
RGB observation encoder, mode selection, optimizer, loss, validation, resume
and hierarchical inference. The Stage 1 adapter stays frozen.

Legacy V1 prefix callers can still use `sample_stage2` and
`training.stage2.long_clip.prepare_pair`. The OACA runner uses
`epoch_plans`, `read_draw` and `prepare` on original IDs.
