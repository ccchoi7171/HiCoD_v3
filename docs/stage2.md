# Stage 2 · Observation-Anchored Cooperative Attention

V3 uses one LTX-2.5 video DiT with a frozen [Stage 1](training.md#stage-1)
adapter. Standalone Stage 1 has no OACA parameters.
[configs/stage2.yaml](../configs/stage2.yaml) selects `v_only` by default.
The data layout, masks and mixed-noise sampler are inherited. The production
Stage 2 dataset and sampling policy are still open decisions.

## From observations to context

1. [active.py](../training/stage2/active.py) reads the union of center and
   reference RGB crops with causal VAE history. Full-canvas GT supplies
   the noisy training state and velocity target. Only independently encoded
   observations supply clean conditioning. Inference only needs the visible video.
2. [memory.py](../hicod/memory.py) assigns each inactive original latent ID
   between adjacent Actives to its nearest Active, sharing exact midpoints.
   The global set determines ownership before restricting it to a window.
   For global IDs 16, 24, 32, 40, 48 the contexts of 24, 32, 40 contain
   20–28, 28–36 and 36–44. Each center occurs once. No edge is extrapolated.
3. [context.py](../hicod/context.py) encodes one owner's variable-length
   time series at a time. The shared four-block Temporal Focal Transformer
   uses width 256, eight heads, 4×4 spatial windows, all valid times,
   signed causal time offsets and full-canvas spatial coordinates.
   Each window also reads one spatially pooled K/V token per time.
   Pooling counts only valid cells. Padding is masked. The output keeps all
   valid times and observed spatial cells.
4. Every video block in [dit.py](../hicod/dit.py) supplies the input of its
   video self-attention after timestep conditioning and AdaLN. The block's
   [local readout](../hicod/oaca.py) constructs one query per canvas token
   from this hidden state, the observed value and position including a
   visibility bit. Observed means the complement of the generation mask.
   The clean observation term is zero in generated regions. Queries read
   every valid token of their own context using 8 heads at width 256.
5. A row with no non-center reference contributes zero projected context
   and can still receive other Active values. With no references anywhere
   in a window, native Stage 1 continues from the current latent state.

## Single joint attention

Let Q and K be the original projected, normalized, rotated video queries
and keys, V the video values, H the native per-head width, B the existing
attention bias, and R the per-token local readout. Each video block has its
own readout and bias-free final projections. Both modes learn the local Q/K/V.

```text
S_H    = Q Kᵀ / sqrt(H)
ΔV     = W_VR R
v_only = softmax(S_H + B) (V + ΔV)
S_R    = (W_QR R) (W_KR R)ᵀ / sqrt(d_r)
qkv    = softmax(S_H + S_R + B) (V + ΔV)
```

[attention.py](../hicod/attention.py) attaches ΔV to the source values.
V-only uses the original attention callable. QKV concatenates the scaled
context channels inside each head using α = (H / d_r)^(1/4) on both Q and K,
pads V, specifies the original scale and removes the padding from the output.
This keeps N Active tokens and one joint softmax. It preserves the LTX SDPA
backend priority. Native head gates, output projection, residual, text
attention and FFN run in their original order.

W_VR starts at zero. QKV also initializes W_KR to zero and W_QR conventionally
so that the first gradient reaches W_KR. The default context head width is 16.
The 48-block video model has 114,977,792 trainable parameters in V-only
and 127,560,704 in QKV. The shared encoder accounts for 3,255,296 in either
mode. The DiT, Stage 1 LoRA, VAE and text encoder remain frozen.

## Objective and accounting

Each supervised draw makes one DiT prediction. The valid set includes
generated, moving tokens at positive sigma. Waiting frames remain visible
in attention. [objective.py](../training/stage2/objective.py) reports
unweighted FM and optimizes the following weighted loss.

```text
w       = 1 + boundary_extra × generated_boundary
FM_w    = sum(valid × w × mean_channels((v_pred − v_target)²)) / sum(valid × w)
ẑ₀       = z_σ − σ v_pred
L       = FM_w + temporal_weight × L_rel
```

The boundary extends one latent token into the generated area by default,
with extra weight 0.25. L_rel compares predicted and target clean-latent
differences on the intersection of valid generated cells for consecutive
valid Active pairs. Pair weights are 1 / max(global latent ID gap, 1) and
are normalized by their sum. No valid pair gives zero. The initial temporal
weight is 0.05. Setting both weights to zero recovers plain masked FM.

The [runner](../training/stage2/runner.py) uses FP32 OACA parameters,
BF16 activations, gradient checkpointing, serial microbatches of one,
four draws per accumulation group, AdamW at 1e-4, weight decay 0.01 and
gradient clipping at 1.0. Only trainable draws contribute to the mean,
including at the last partial group. An empty group consumes its draws
without backward, optimizer or scheduler updates. An entirely ineligible
epoch fails. Dense 16-latent Short draws are D0 and contribute evaluation
only. Long draws use available even strides from 2 through 16.

Validation uses a fixed draw per original. The score is 0.2 × Short FM
plus 0.8 × Long FM when both sources are available. Check applicable FM,
bypasses and per-block signals independently. A matched ON/OFF diagnostic
uses the same input and seed and does not affect checkpoint selection.
A Short-only result cannot establish the value of OACA.

## Commands

Run at the repository root after [model setup](../README.md#model-setup).
Use the actual relative paths of the checkpoint and input video. Fresh
training requires the Stage 1 split file beside the adapter. Keep every
experiment in its own output directory.

```bash
S1=outputs/v3/stage1/best.safetensors
V=outputs/v3/stage2/v_only
Q=outputs/v3/stage2/qkv
SRC=inputs/sample.mp4

# Verification without optimizer steps
python train.py --stage stage2 --check-data
python train.py --stage stage2 --simulate 100
python train.py --stage stage2 --dry-run --stage1-adapter "$S1"
python train.py --stage stage2 --dry-run --stage1-adapter "$S1" --oaca-mode qkv
```

Choose one command for a new run or its matching resume after deciding
the training policy. The following commands perform optimizer updates.

```bash
python train.py --stage stage2 --config configs/stage2.yaml --stage1-adapter "$S1"
python train.py --stage stage2 --config configs/stage2.yaml --stage1-adapter "$S1" --oaca-mode qkv

python train.py --stage stage2 --resume "$V/last.safetensors"
python train.py --stage stage2 --resume "$Q/last.safetensors"
```

For evaluation use the matching checkpoint and the original validation data.
Use `--diagnose` for a paired comparison, `--no-oaca-ablation` to skip the
extra comparison and `--disable-oaca` to evaluate just the frozen path.

```bash
python train.py --stage stage2 --validate --resume "$V/best.safetensors" --diagnose
python train.py --stage stage2 --validate --resume "$Q/best.safetensors" --diagnose
python train.py --stage stage2 --validate --resume "$Q/best.safetensors" --disable-oaca

python infer.py --pipeline hierarchical --input "$SRC" --checkpoint "$S1" --output outputs/v3/stage1.mp4
python infer.py --pipeline hierarchical --input "$SRC" --checkpoint "$V/best.safetensors" --oaca-mode v_only --output outputs/v3/v_only.mp4
python infer.py --pipeline hierarchical --input "$SRC" --checkpoint "$Q/best.safetensors" --output outputs/v3/qkv.mp4
python infer.py --pipeline hierarchical --input "$SRC" --checkpoint "$Q/best.safetensors" --disable-oaca --output outputs/v3/off.mp4
python infer.py --pipeline hierarchical --input "$SRC" --checkpoint "$Q/best.safetensors" --no-oaca-cache --output outputs/v3/uncached.mp4
```

The [hierarchy](architecture.md#hierarchical-inference) keeps the 16-frame
window, overlap 4, insertion interval 8, waiting step 24 and 30 local updates
by default. Newly inserted frames start with Gaussian noise outside the RGB
observation. Each step recomputes local readouts. A 512 MiB inference-only
cache reuses static encoder outputs for matching banks, owners, references,
model revisions, devices and dtypes. Each video gets a fresh cache.
`python -m inference.budget` counts pairwise interactions. Measure peak VRAM on the target device.

## Checkpoints

For a new run the explicit mode takes precedence over the YAML mode, which
defaults to `v_only`. When reading a checkpoint, omission restores its own
mode. An explicit conflict fails. The weights are independent for each mode.

- `.safetensors` contains only `oaca.*` tensors. Metadata stores
  `hicod_oaca`, schema version 1, all OACA dimensions, backbone, hierarchy,
  the Stage 1 relative path and its SHA-256. Use `--stage1-adapter` to
  relocate exactly that file on resume, validation or inference.
- Keep the paired `.pt` for training resume. Its run ID and step must match.
  State includes the optimizer, scheduler, RNG, data fingerprint, consumed
  cursor, completed updates, validation history and pending validation.
  Keep the matching validation metrics with the run.
- The clock identifier `schedule_version: v2` records the original Stage 1
  equal-cycle schedule. Stage 2 accepts only `hicod_oaca` schema 1.
  [models/checkpoint.py](../models/checkpoint.py) validates the backbone,
  Stage 1 digest, mode, configuration, tensor names, shapes and dtypes.
  Each mode starts from a mixed-rank Stage 1 adapter.
