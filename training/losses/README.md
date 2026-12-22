# Stage 2 objectives

Each training draw uses the existing masked flow target. The loss mode selects how to supervise the additional contribution of peripheral observations. The portable adapter contains the Cooperative and OACA weights needed for inference.

| Mode | Eligible draw | Trainable auxiliary parameters |
| --- | --- | --- |
| `fm` | One Full prediction | None |
| `fm_mrs` | Center under no-grad, Full, and a second local read at the first memory block | One bias-free FP32 projection |
| `fm_mcd` | Center under no-grad, then Full | None |

## Three objectives

**FM.** At Active noise level σ the input is `(1−σ)z + σε` and the velocity target is `t = ε−z`. Stage 2 averages `(F−t)²` over the generated cells of moving positive-sigma Actives and their channels. Stage 1 keeps the LTX masked per-sample reduction and then averages across the batch. The implementation is in [flow_matching.py](flow_matching.py).

**MRS.** The first local memory block reads the full observable set and the center slots using the same R query. Given its outputs `U_F, U_C` and the current model's final Center velocity `C`, the objective is `FM + λ mean((W(U_F−U_C) − stopgrad(t−C))²)`. Both local reads receive gradients. The nonzero-initialized training projection and its AdamW state live in the training checkpoint. The historical MRS coefficient is 0.1. [mrs.py](mrs.py)

**MCD.** For each eligible physical Active, let `r = t − stopgrad(C)`, `d = F − stopgrad(C)`, and let brackets mean the average over its valid generated cells **and** channels.

```text
a      = sqrt(⟨d²⟩ + τ²)
MCD_i  = −⟨r d⟩ / (s_r a)
L      = FM + λ mean_samples(mean_eligible_Actives(MCD_i))
∂MCD_i/∂d = −(r − ⟨r d⟩ d / a²) / (N_i s_r a)
```

`N_i` counts scalar elements. Valid owners have at least one real noncentral observation under the selected reference policy. A completed owner, an observed/padded cell, or an empty sample contributes no auxiliary supervision. The packed training forward handles one example at a time. The reduction also accepts multiple samples with unequal owner counts and assigns zero to an empty sample. Velocities are promoted before subtraction. The scale `s_r` is fixed, and the denominator remains differentiable. [mcd.py](mcd.py)

The initial research configuration is `λ=0.005`, `τ=0.01`, `s_r=1.0`. For `d=0`, equal masks and equal reductions, the weighted MCD/FM **output** gradient norm ratio is `λ/(2 s_r τ)=0.25`. Parameter Jacobians, eligibility and owner weighting can change that ratio. At `d=r`, FM has zero gradient and MCD can retain a small gradient because τ is positive. At `d=3r` the correction has perfect cosine but Full squared error is four times the Center error. Use absolute Full FM and the paired gain to evaluate a model.

## What the two predictions share

Both predictions use the same draw, noisy latents, sigma vector, mask, prompt, coordinates, parameters, dropout state and initial R rows. Full's real reference map determines eligibility in both passes. Center keeps H and its own observed crop in the local softmax. It excludes peripheral K/V from that softmax and preserves the subsequent R, joint attention, text and FFN path. The trainer runs Center first, releases its activations, and retains its velocity only at eligible tokens. The Full pass starts at the saved RNG state. A zero MCD weight or no eligible tokens skips Center. D0 eligibility follows the actual reference map.

## Gradient routing and cost

| Phase | Cooperative LoRA | Context LoRA, score projections and gates |
| --- | --- | --- |
| Context warm-up | Frozen | FM + λ MCD |
| Joint fine-tuning | FM | FM + λ MCD |

Warm-up uses one combined backward. Joint training first backpropagates weighted MCD into the selected OACA leaves, then FM through the same Full graph. Paths through shared blocks stay differentiable. The training helper accumulates directly into leaf gradients, and the existing optimizer reduces across ranks, divides by the actual eligible-draw count and clips the combined global norm once per update. This adds one no-grad forward per eligible MCD draw and, in Joint, an additional reverse traversal, with recomputation when gradient checkpointing is enabled. MCD introduces no trainable tensors or optimizer state. [Training integration](../stage2/validation.py) · [Selective backward and clipping](../stage2/optimization.py)

## Diagnostics

From the project root with the Stage 1 adapter and training data in place, run a no-update probe such as

```bash
python train.py --stage stage2 --dry-run --oaca-mode qkv --loss-mode fm_mcd \
  --stage1-adapter outputs/v3/stage1/last.safetensors \
  --diagnose-mcd-gradients joint_finetuning
```

Use `context_warmup` for frozen Cooperative parameters. Use `--init-stage2-adapter PATH` in place of `--stage1-adapter PATH` to inspect an already open memory path at saved weights. Select a known Long example with `--sample SUBSET/ID` when comparing checkpoints. To reproduce the original QKV overfit, use the same archive and `--memory-reference-policy midpoint`.

The diagnostic takes two unweighted reverse passes on one paired draw. For each role and the first, middle and last block it records `||g_F||²`, `||g_M||²` and their inner product internally. From these it reports norm ratios, cosine, and the angle between `g_F` and `g_F+λg_M` for λ = 0.001, 0.002, 0.005, 0.01 and 0.02. Frozen, connected-zero and unused leaves are counted separately. The Memory Value group includes the shared Context V parameters and the gate. Its norm overlaps the Context V and gate groups.

Each candidate's global clip factor includes every trainable role, including Cooperative in joint fine-tuning. The probe compares its clipped gradient with the independently clipped FM-only gradient. It measures a single draw. A multi-draw AdamW step also depends on accumulation, optimizer history and weight decay. The 10–30% OACA ratio is an exploratory reference for the fixed weights. The trainer never adapts λ to meet it. [Gradient diagnostic](diagnostics.py)

The training and validation records include the full-draw `loss_fm` and the separately paired `center_fm` and `full_fm` with the MCD mask and owner weighting. Compare `center_minus_full` with `correction_gain = 2⟨r d⟩ − ⟨d²⟩`. Both are positive when the correction reduces error. RMS, cosine, its valid-owner count and `improved_active_ratio` distinguish size, direction and coverage. At zero residual or zero correction the cosine is undefined. The best checkpoint uses the existing absolute Long-context Full FM score.

## Configuration and checkpoints

Select `--loss-mode fm`, `--loss-mode fm_mrs --mrs-weight 0.1`, or `--loss-mode fm_mcd --mcd-weight 0.005 --mcd-tau 0.01 --mcd-residual-scale 1.0`. Fresh shipped YAML selects MCD. A legacy YAML using only `type: masked_flow_matching` (optionally `mrs_weight`) keeps its original objective. The historic standalone CLI option `--mrs-weight 0` selects FM and a positive value selects MRS. An explicit MRS mode requires a positive MRS weight. An explicit MCD mode accepts weight zero for an exact FM ablation.

Use `--resume` for the same experiment at the saved joint optimizer/accumulation-group boundary. New checkpoints bind the loss mode, objective configuration and implementation version. Older FM/MRS runs use their saved configuration, optimizer groups and projection where available. `--init-stage2-adapter` loads only the model for a fresh experiment in a separate output directory. Adapter inference uses the native OACA inputs and never constructs a loss head. [Mode resolution](factory.py) · [Checkpoint implementation](../trainer.py)
