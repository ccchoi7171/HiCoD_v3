# Stage 2 · Observation-Anchored Cooperative Attention

Stage 2 uses one LTX-2.5 video DiT. Each eligible Active reads a local
observation bank, updates its context state and shares that state through
the existing joint attention. Only Active tokens have a generation state,
a velocity and an Euler update. See the [block diagram](architecture.md#joint-denoising)
and the [training inventory](training.md#datasets).

## Relative observation time

[Observation preparation](../training/stage2/active.py) crops visible RGB
before frozen causal VAE encoding. The unique union of requested IDs
preserves the original temporal alignment. The full-canvas target cache
supplies noisy generated cells and their velocity targets only.

The `oaca.reference_policy` setting chooses the neighborhood on the original
latent timeline. New Stage 2 runs use `next_active`. With physical layout
depth D, the gap is `g = 2**D`, including when the noise depth has been
remapped or only a subset of Actives enters a draw. An owner a reads all
available observations from a−g through a+g, endpoints included. A real
neighboring Active supplies its clean crop even if it belongs to another
window. Its generated cells participate only in joint H attention. Reference
rows are formed on the full timeline before slicing overlapping windows.
Missing observations and the final latent arising solely from RGB padding
supply no memory. A usable center appears once per eligible owner.

The historical `midpoint` policy assigns each inactive latent between
adjacent global Actives to its nearest owner, sharing exact ties. Each
eligible owner also reads its center. At D0 this policy runs the native
Cooperative path. Both policies propagate observed RGB through the same
mask, causal VAE and patch projection. The physical frame indices drive
distance and compression.

For `next_active`, signed time is `(m-a)/g`. For `midpoint`, the divisor
is the neighboring global Active gap on the corresponding side. The packer
interpolates the window's native causal time bounds on the Active rank grid.
Window edges extend the local step. Existing interior midpoint observations
keep their coordinates, and a new neighboring Active lies at −1 or +1.
Clipping and gaps in the observation bank preserve this denominator.
With gap 4, Active 20 reads IDs 16…24 at offsets −1…+1 in increments of
0.25. With gap 1 it reads 19, 20 and 21 at offsets −1, 0 and +1.

Fresh `next_active` runs use the **light** spatial pooling schedule. Each
observed time keeps its own tokens and signed temporal coordinate. For
distance $d=|m-a|$, the square spatial kernel has side length

$$
k(0)=1,\qquad k(d)=2^{\lfloor\log_2 d\rfloor}\quad(d\ge1).
$$

The center and both immediate neighbors retain every spatial token.
Distances 2–3 use 2×2, 4–7 use 4×4, 8–15 use 8×8 and 16–31 use 16×16.
The kernel doubles again at each subsequent power of two. The `midpoint`
schedule keeps its original kernels of 1×1 at distances 0–1, 2×2 at 2–4
and 4×4 beyond 4.

Let $M$ be the unpooled token count of **one visible crop** and $g=2^D$
the physical radius. For an interior owner with every observation present,
the ideal area estimate for its entire memory row is

$$
T(g)=M\left(1+2\sum_{d=1}^{g}k(d)^{-2}\right).
$$

Each full band $2^j\le d<2^{j+1}$ has $2^j$ frames on each side and
contributes $2M/2^j$. Including the center, the ideal series converges to
$M+2M\sum_{j=0}^{\infty}2^{-j}=5M$.

| Depth | Radius | Ideal memory / $M$ | Packed tokens, light | Packed tokens, midpoint |
| --- | ---: | ---: | ---: | ---: |
| D0 | 1 | 3 | 864 | 0 |
| D1 | 2 | 7/2 | 1,008 | 864 |
| D2 | 4 | 33/8 | 1,188 | 1,008 |
| D3 | 8 | 145/32 | 1,308 | 1,296 |
| D4 | 16 | 609/128 | 1,396 | 1,440 |
| D5 | 32 | 2,497/512 ≈ 4.877 | 1,458 | 1,728 |

The packed counts use a 24×12 crop at canvas origin (0,0), so $M=288$.
A 32×32 kernel covers the whole crop with one token. Each occupied tile
contributes one token even at a partial edge, and its feature and spatial
position average only the valid cells. Crop offsets can split a tile,
so discrete counts can exceed the ideal estimate. Video boundaries and
missing observations reduce the number of contributing times.

## One prediction

[The shared forward](../hicod/dit.py) prepares the LTX arguments once.
H contains one full canvas per Active. Observed cells and M use sigma zero.
R starts as a differentiable copy of projected H for eligible owners.
The following order applies to each [video block](../hicod/oaca.py).

1. Compute native H Q/K/V once with entry normalization, timestep AdaLN,
   Q/K normalization and native RoPE. Reuse the uncorrected H K/V locally.
2. Each R query attends only to its own H and M in one local softmax.
   Equal-length rows can share a batch. M is a static input to the native
   K/V projections. It has no queries, text attention or FFN.
3. Complete R's native head gate, output projection, residual, text
   attention and FFN. Read the updated R through that block's pre-attention
   normalization again to obtain Z. Carry the residual R into the next layer.
4. Add `ΔV = g × Vctx(Z)` in source order. Vctx shares the memory V
   projection and omits its bias. Run [joint attention](../hicod/attention.py)
   across the N Active tokens. Finish H using the native operations once.
   The last R FFN contributes to the last joint attention.

```text
S_H = Q_H K_H^T / sqrt(d_h)
V-only   Y = softmax(S_H + bias) (V_H + ΔV)
QKV      Y = softmax(S_H + Q_C K_C^T / sqrt(d_r) + bias) (V_H + ΔV)
```

QKV concatenates head channels with scale factor `(d_h/d_r)^(1/4)` on
both context factors, passes the explicit native scale to SDPA and removes
the zero padding on V afterward. The joint sequence length stays N.
An ineligible owner contributes exactly zero ΔV and zero score factors.
Its H can still receive other owners' values. With no eligible owners or
`--disable-oaca`, the current Cooperative weights run on the native path.

`--memory-query-blocks all` resolves to the loaded video block count L.
An integer K must be in 1…L. After K the R queries keep reading their
own H and transmitting context. Only the M reads end. Later layers omit
the unused Context K adapter. The insertion interval controls the timeline
independently.

## Parameter roles

| Call | Cooperative | Additional Context LoRA |
| --- | --- | --- |
| H self-attention and FFN | Inherited Stage 1 targets | None |
| Local R query, output and FFN | Same shared projections | Q, Out, FFN input and output |
| M K/V | Same shared projections | K and V |
| Updated R transmission | Shared V without bias | Same V as the M read |
| Text, timestep, patch and prediction head | Original target map | None |

Context A starts random, B starts zero and one FP32 scalar g per layer
starts at zero. QKV alone adds a nonzero query and zero key projection.
At initialization both modes preserve the original velocity prediction.
FM can update the gate and QKV key on the first backward. With MRS enabled,
the first local Q/K/V Context LoRA B matrices can also receive gradients
immediately. Their A matrices begin receiving gradients after B moves off zero.

The following counts use the 48-block video model, 32 heads, width 4096,
FFN width 16384, all memory blocks and the shipped ranks. The trainable
manifest records the actual target, block, dtype, rank, alpha and count.

| Role | FP32 parameters | Starting LR | AdamW decay |
| --- | ---: | ---: | ---: |
| Cooperative, mixed rank 128 and text rank 64 | 558,891,008 | 1e-5 in 2B | 0.01 |
| Context, rank and alpha 128 | 452,984,832 | 1e-4 | 0.01 |
| Gates | 48 | 1e-4 | 0 |
| QKV score, 16 channels per head | 201,326,592 | 1e-4 | 0.01 |
| MRS projection, 4,096 to 128 channels | 524,288 | 1e-4 | 0.01 |

| Mode | Trainable in 2A | Trainable in 2B |
| --- | ---: | ---: |
| V-only | 452,984,880 | 1,011,875,888 |
| QKV | 654,311,472 | 1,213,202,480 |
| QKV with MRS | 654,835,760 | 1,213,726,768 |

## Draws, loss and updates

The [default training settings](../configs/stage2.yaml) use 3,000 Long originals.
Each original supplies one shared GT video latent, one shared caption embedding and three
full-time observation latents with different spatial crops. One epoch is one traversal
of the six draws below. This gives 9,000 observation caches, 18,000 draws and 4,500
optimizer updates on one GPU with batch size one and accumulation four.

| Draw per original | Timeline used for the inference clock | Supervised window |
| --- | --- | --- |
| 1 full | Entire valid original | Up to 16 Actives at the original's coarsest depth during the first insertion interval |
| 3 intermediate | One length from each third of the integer range from 17 to 80% of the original | A legal window at a sampled clock step, including D0 |
| 2 D0 | D0 insertion and a step in the latter half of D0 | Two separate windows of consecutive real anchors |

`disjoint_full` plans the six draws together in original latent coordinates. It reserves the
coarsest Full Actives and assigns Middle and D0 windows without reusing an Active, including
completed Actives. The five Middle/D0 windows also have disjoint first-to-last Active intervals.
Among feasible placements at the chosen clocks, the sampler favors the greatest total number
of native Actives and breaks ties with the draw seed. Shorter legal inference windows fit dense
grids. Overlapping observation references are allowed so nearby Actives retain their real context.

Each crop serves two draws per original. Six seeded rounds each visit every original once.
The order within a round mixes Full, Middle and D0 across different originals and balances
the three mask slots before distributed sharding. After three rounds each original has contributed
one draw from each of its three crops. The default is one traversal. For a shorter
training run, `--stop-after-draws 6000` checkpoints after the first finished accumulation
group reaching that absolute draw count. Resume from `last.safetensors` without the limit
to continue the same order, noise seeds and learning-rate schedule.

The physical layout and the sampled global clock use the same depth. The insertion interval is
eight steps, the maximum window is 16 and the overlap is four. Scheduled draws (80%) follow the
inference sigma vector. Shared-uniform (10%) and independent (10%) draws resample positive
levels for unfinished Actives. Completed Actives stay at sigma zero. Explicit D0 draws are
eligible during both optimizer phases. The 100-update Context-only warm-up and the subsequent
joint phase use the same draw policy.

### Source cache

Set `data.source_manifest` or `--source-manifest` to the JSONL. Schema 2 accepts an absolute
path on a mounted data volume or a project-relative path. The default is
`cache/observations/manifest.jsonl`. Each row describes one `longvideos` original by `schema`
(2), `subset`, `id`, `num_frames` (original RGB length), and `slots`. The optional `group` and
`source` identify the original for splitting. To reproduce custom source groups across
RGB and cached inputs, include their metadata in the shared `data.manifest` or group
assignments in `data.groups`. `latent` and `condition` can override the
project-relative GT and caption paths. Their defaults are
`cache/videos/longvideos/<id>.pt` and `cache/captions/longvideos/<id>.pt`.

Each slot records its `index` (0, 1 or 2), a shard `path` relative to the manifest directory, a shared manifest/payload
`identity` (64 lowercase hex characters), observed crop
`bbox_latent` and `bbox_pixel` in XYXY coordinates with exclusive upper bounds, `mask_type`
and `actual_generation_ratio`. The producer samples three distinct boxes from the existing
Stage 1 masking distribution. Each slot covers the full original timeline. Encode **only the visible RGB
rectangle**, using the same input normalization, VAE, temporal padding and tiling as inference.
Each source PT contains `schema` (2), `sample_id`, `slot`, `identity`, `source_frames`
(RGB length), `fps` (24), `canvas_size` ([24, 24] in latent cells), `bbox_latent` and
`latents` (contiguous BF16 `[128, T, crop_h, crop_w]`). The shared GT file covers
the entire target canvas. Reuse it and the caption embedding for all three slots.

The default `disjoint_full` training configuration reads cached Long observations.
`--long-input-source rgb` selects observed RGB at the same Full, Middle and D0 draws.
Both input modes use the same Active IDs, reference windows and noise schedule.
The RGB path for this sampler uses the seeded crop for the same mask slot.
The [training guide](training.md#choosing-the-observation-source) also covers mixed
RGB and latent inputs for Stage 1.

Build the cache on a CUDA host with the original Long inventory and mounted shard directory:

```bash
PYTHONNOUSERSITE=1 python -m training.stage2.cache_observations \
  --catalog /path/to/long/catalog.json --output-root /path/to/new/source-bundle
python train.py --stage stage2 --check-data --source-manifest /path/to/new/source-bundle/manifest.jsonl
```

The writer publishes a partial manifest containing completed triplets and publishes
`manifest.jsonl` when all triplets are complete. Rerunning the same command checks existing
shards and resumes missing slots. Archived `paired_full` configurations still read the two
project-relative slots in their schema-1 manifest and replay their original sampling order.

For an RGB length F and VAE stride 8, the training timeline has
`1 + floor((F-1)/8)` real anchors. A source cache may also contain the terminal VAE padding
cell. The sampler uses only the real anchors. A draw gathers GT at the Active IDs and
observations from the chosen slot at the union of Active and Memory IDs, in original time
coordinates, bounded by the selected interval. With `next_active`, D0 reads the center and
the available immediate neighbors.
The source reader memory-maps the cache and materializes those selected slices. Numeric
validation uses the same source reader. Optional RGB validation rendering also needs the
original MP4 for image-space scoring.

Run `--simulate 18000` for a complete synthetic traversal or `--check-data` to check a
materialized manifest. To reproduce an archived on-demand RGB run, pass its saved YAML via
`--config`. This selects its original repeat count, resampled spatial mask, time sampling
and optimizer resume contract.

The [flow matching objective](../training/losses/flow_matching.py) averages FP32
`(velocity - (noise - clean))²` over channels and valid generated tokens
of moving Actives with positive sigma. Invalid entries are selected out
before arithmetic. Each eligible draw contributes equally to the group
mean. Completed Actives remain visible to attention. Validation counts them
separately and excludes them from FM averages and noise bins.

### Memory Correction Direction

Fresh Stage 2 training uses `fm_mcd`. A no-gradient Center prediction on
the same draw keeps each eligible owner's R, H and own clean observation.
Full additionally reads peripheral observations. MCD supervises the change
in the final velocity of each eligible Active through joint attention.
The fixed starting weight is 0.005, with tau 0.01 and residual scale 1.
Warm-up applies both signals to OACA. Joint fine-tuning also applies FM to
Cooperative LoRA. Both phases clip the accumulated gradient once.
The paired metrics and five-weight diagnostic are described in the
[loss guide](../training/losses/README.md).

### Memory Residual Supervision

Select `--loss-mode fm_mrs --mrs-weight 0.1` to reproduce the MRS
objective. For a prepared draw it uses

```text
v_target = noise - clean
L_FM     = mean_FM((v_full - v_target)^2)
r_target = stop_gradient(v_target - v_center)
L_MRS    = mean_MRS((W_phi(U_full - U_center) - r_target)^2)
L_train  = L_FM + mrs_weight * L_MRS
```

The Center velocity comes from a no-gradient run of the entire DiT on
the same noisy latent, sigma, mask and caption. The Full reference map
determines which owners initialize R. Center retains each such owner's
H and clean observation crop, native time coordinates, gates and joint
QKV attention. Only the owner's center memory slots enter its local softmax.
This excludes crops from adjacent Actives as well as other peripheral times.
The auxiliary run preserves the RNG state used by the Full prediction.

Inside the first memory-reading block of the Full run, a second local
read uses the same R query, H keys and values and projected center K/V as
the normal read. Both local outputs participate in backpropagation. Their
difference is taken before the R output projection, residual, text attention,
FFN, gate and joint score. The MRS gradient therefore reaches the first
local query and memory K/V adapters directly. FM still supervises how
subsequent gates and score projections use the retrieved information.

One bias-free, small-nonzero-initialized training head maps each selected
token to the velocity channel dimension. MRS averages over channels and
generated tokens of moving, positive-sigma owners with at least one
noncentral reference. Sparse R rows use their exact indices in the Full H
sequence. A draw without eligible tokens runs only FM. With `--mrs-weight 0`
the training path also omits the head. A positive weight chooses a separate
fresh output directory by default.

* The first 100 successful optimizer updates are Context-only (2A).
  Cached training includes D0 during warm-up using real adjacent observations.
  Setting the warm-up to zero starts joint fine-tuning immediately.
* From update 101 (2B), Cooperative LoRA also learns. A native-only group
  advances only Cooperative AdamW state. The same optimizer survives the transition.
* The [optimizer](../training/stage2/optimization.py) uses FP32 masters,
  BF16 compute, gradient checkpointing, batch size one, accumulation four
  and global norm clipping at 1.0. Across ranks and at a partial tail, divide
  by the actual global eligible count. A missing training target is an
  error because the plan requires supervision on every draw.
* The LR stays constant by default. Setting `final_learning_rate` selects
  linear decay over planned successful updates, including partial groups.
  A short run may end entirely in 2A.

## Checkpoints and comparisons

[The loader](../models/checkpoint.py) reads the original mixed-rank Stage 1
adapter once on fresh initialization. Keep its matching `split.json` beside
it. The Stage 1 format is unchanged. A shared Stage 2 `.safetensors` uses
`hicod_oaca_shared`, version 3. It stores current `cooperative.*` and
`oaca.*` tensors, original path and SHA-256, base identity, role manifest,
block counts, configuration, split and settings fingerprints, schedule,
run ID and step. `schedule_version: v2` identifies the linear clock.
Checkpoints with the old encoder or a `waiting_step` field are rejected.
Keep old experiments separate.

The matching `.pt` holds optimizer, scheduler, RNG per rank, sampler cursor,
phase, role update counts and validation state. MRS runs also store the trained
projection in this file. The portable adapter records the training objective
as metadata. FM and MCD have the same model tensor layout. The best
checkpoint is selected by the absolute masked FM of the normal Full prediction.
Resume at a completed
group with the same data, world size and settings. At resume the sampler
replays earlier metadata to recover coverage without decoding the videos
again. The memory reference policy is part of the run identity. Existing
schema-3 adapters without a policy field restore `midpoint`, including the
original pooling and settings fingerprint. Existing `next_active` adapters
with the previous explicit 1×1, 2×2, 4×4 and 8×8 schedule keep those
kernels and their original distance cutoffs of 1, 4 and 16. New
`next_active` adapters record `spatial_pool: [{max_distance: null, kernel: dyadic}]`.
Validation, resume and inference use the pooling schedule saved with the adapter.
An explicit conflicting policy is rejected. For a paired comparison start
each policy from the same Stage 1 adapter. Only rank zero writes.
Use `last.safetensors` for in-place resume or choose a separate empty
directory for a numbered checkpoint. An explicit architecture conflict
fails. Fresh CLI options override YAML, and omitted resume or inference
options restore the saved architecture.

The default inventory has **no validation split**. Validation requires a
separately configured, matching split for both stages. It never borrows
training samples. The best score is mean masked FM for fixed eligible Long
draws. No such draws means no best update. Validation reports Short and Long
context and native-only results separately. Optional video evaluation computes RGB
PSNR from generated-region MSE on [0,1] samples before observation copying
and compression. Aggregation weights videos by the number of generated
RGB values.

A uses original Stage 1 weights, B uses the adapted Cooperative weights
with OACA disabled and C uses the complete Stage 2 checkpoint. All three
share the Stage 2 clock and inputs. C minus B measures the effect of
enabling context at those weights. B minus A includes joint adaptation.
Only A needs the original file. The standalone Stage 1 sampler uses its
own LTX curve without waiting.

## Commands

Run from the project root. Set `SRC` to a project-relative input path.
A `next_active` checkpoint can read memory with two real latent times even
when the entire clip runs at D0. A `midpoint` checkpoint needs a layout with
inactive observations. To reproduce a legacy fresh training run, pass its
saved RGB training YAML and the original reference policy.

```bash
S1=outputs/v3/stage1/last.safetensors
V=outputs/v3/stage2/v_only_next_active/last.safetensors
Q=outputs/v3/stage2/qkv_mcd_next_active/last.safetensors
SRC=inputs/sample.mp4

bash tests/run.sh --critical
bash tests/run.sh
python train.py --stage stage1 --simulate 100
python train.py --stage stage2 --simulate 18000
python train.py --stage stage2 --oaca-mode qkv --simulate 100
python train.py --stage stage2 --memory-query-blocks 5 --simulate 100
python train.py --stage stage2 --check-data
python train.py --stage stage2 --dry-run --stage1-adapter "$S1" --oaca-mode v_only --loss-mode fm
python train.py --stage stage2 --dry-run --stage1-adapter "$S1" --oaca-mode qkv --loss-mode fm_mcd
```

The next four commands perform training. Choose one fresh run or its
matching resume command. Each mode has its own output directory.

```bash
python train.py --stage stage2 --stage1-adapter "$S1" --oaca-mode v_only --loss-mode fm
python train.py --stage stage2 --stage1-adapter "$S1" --oaca-mode qkv --loss-mode fm_mcd
python train.py --stage stage2 --resume "$V"
python train.py --stage stage2 --resume "$Q"
```

With a matching held-out split, run the three validation paths. Use
`--diagnose` on C to add an identical-input OFF prediction to eligible draws.

```bash
for CK in "$V" "$Q"; do
  python train.py --stage stage2 --validate --resume "$CK" --original-stage1 --stage1-adapter "$S1"
  python train.py --stage stage2 --validate --resume "$CK" --disable-oaca
  python train.py --stage stage2 --validate --resume "$CK" --diagnose
done
```

Standalone inference and matched comparisons use distinct output names.

```bash
python infer.py --input "$SRC" --checkpoint "$S1" --output outputs/v3/standalone.mp4
for CK in "$V" "$Q"; do
  DIR=$(dirname "$CK")
  python infer.py --input "$SRC" --checkpoint "$CK" --original-stage1 --stage1-adapter "$S1" --output "$DIR/A.mp4"
  python infer.py --input "$SRC" --checkpoint "$CK" --disable-oaca --output "$DIR/B.mp4"
  python infer.py --input "$SRC" --checkpoint "$CK" --output "$DIR/C.mp4"
done
```

For independent output locations change `--output`. Use `--no-oaca-cache`
for an uncached comparison. The original adapter can be moved within the
project and supplied via `--stage1-adapter` if its digest matches.

## Cost and inference

Every latent receives 30 consecutive linear updates from its insertion.
For an Active inserted at global step `b`, its sigma at step `t >= b` is
`max(30 - (t - b), 0) / 30`. With the default insertion interval of eight,
Actives inserted at steps 0, 8 and 16 finish at 30, 38 and 46. Each stays
fixed from its own completion. The last insertion determines the total
step count, `initial_depth * insertion_interval + 30`.
Every window at a step sees the same input state. The sampler averages
overlapping velocities before one Euler update and restores observations.
The bounded, per-video cache holds static packed input projections and
rotary factors. All dynamic states are recomputed per prompt and window.

```bash
python -m inference.budget --frames 129 --canvas 256 128 --observation 128 128 --prompts 1
python -m inference.budget --stage stage2 --oaca-mode qkv --memory-query-blocks 5 --frames 129 --canvas 256 128 --observation 128 128 --prompts 1
```

For P cells per owner, N Active tokens and M lengths mᵢ, joint attention
uses N² pairs per head per layer. The first K layers add Σᵢ P(P+mᵢ)
over eligible owners. Later layers add Σᵢ P². QKV adds an N² score term
at width 16 only on windows with context. It widens the 128-channel
attention head to 144 and pads V. The totals count score pairs. R also
needs projections, text attention, residuals and FFN activations. Memory
projections scale with the packed M count. Use the actual token counts,
prompt length, checkpointing and optimizer state when sizing a GPU.
