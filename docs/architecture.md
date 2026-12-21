# HiCoD V3 architecture

The same LTX-2.5 video DiT predicts one velocity for every Active token.
Stage 1 trains mixed-rank LoRA. Stage 2 inherits those weights as
Cooperative LoRA. It trains Context LoRA and transmission gates first,
then fine-tunes both roles together. The backbone remains frozen.
Both stages share the canvas, Active rank coordinates and Euler update.
The [OACA guide](stage2.md) gives the equations and training clocks.

## Inputs and ownership

[training/index.py](../training/index.py) builds the source split before
selecting complete records. [training/data.py](../training/data.py) reads
the cached targets and text. [training/observation.py](../training/observation.py)
decodes only the causal RGB intervals needed by the selected observations.
The visible crop is encoded independently. A full-canvas latent can contain
information from outside that crop, so it is reserved for training targets
and the noisy Active state.

[hicod/memory.py](../hicod/memory.py) stores the observation latents and maps
original time IDs to available entries. Inactive frames between neighboring
global Actives go to their nearest owner. Ties belong to both owners.
[hicod/context.py](../hicod/context.py) adds each owner's center once and
pools valid spatial cells separately at each observation time.
For a global set of 24, 32 and 40 the included intervals are 24–28,
28–36 and 36–40. Restricting an existing global set to a window preserves
the assignments determined by the full set.

The bank holds one latent per original observation. Each owner receives
its own chronological IDs and [relative times](stage2.md#relative-observation-time).
For example, observation 28 has time +0.5 for Active 24 and −0.5 for
Active 32. A training draw uses its sampled Active IDs. Inference computes
the same coordinates once per depth from all current Actives, then slices
the rows for each window. An Active at a window boundary keeps both of
its global neighbors wherever they exist.

## Joint denoising

[hicod/dit.py](../hicod/dit.py) orders the window chronologically and uses
local temporal ranks starting at zero for RoPE and keyframe flags. The
original time IDs determine ownership and the spatial pooling kernel.
Every Active contributes a full canvas of spatial tokens. Observed cells
receive the independently encoded clean crop and timestep zero. Generated
cells receive the Active's own flow timestep.

[hicod/denoising.py](../hicod/denoising.py) constructs the matching noisy
input and target. For a clean latent z and Gaussian noise ε, a generated
cell has input (1 − σ)z + σε and target ε − z. One bidirectional forward
predicts all Active velocities. In [Stage 1](training.md#stage-1-noise)
every Active contributes generated cells to the loss. OACA training
continues to follow its own moving-frame policy.

[hicod/oaca.py](../hicod/oaca.py) initializes R from the projected H once
per prediction. The same video block weights serve both streams.

```text
observed RGB -> frozen VAE -> bank -> per-owner pooling -> M (clean K,V)
mixed noise + visible crop -> H0 -> clone -> R0

one block   H -> native Q,K,V -----------------------------+
                    |                                      |
            R -> Q reads own [H,M] -> residual, text, FFN  |
                                    |                      |
                                    R_next -> g * Vctx ----+ -> joint attention
                                    |                           |
                                    |                 residual, text, FFN
                                    v                           v
                                 next R                      next H -> velocity
```

The [joint kernel](../hicod/attention.py) has one softmax over Active keys.
V-only preserves the Active Q and K projections. QKV adds a separately
scaled context logit. Only the first `memory_query_blocks` layers read M.
Later layers keep R, query their own H and continue delivering updates.

## Hierarchical inference

The [pipeline](../inference/pipeline.py) aligns time to the VAE stride of 8.
Use `--observation-position X Y` and `--observation-size HEIGHT WIDTH` in
output pixels. With a null observation size the source retains its native
size when it fits, otherwise it shrinks proportionally to fit the canvas.
An explicit size sets the exact dimensions of the observed rectangle.

The [spatial planner](../inference/spatial.py) applies a common scale to both
canvas axes and finds the closest 32-pixel grid within `max_canvas_tokens`.
The default limit is 720 spatial tokens per Active, or up to 11,520 Active
tokens in a 16-frame window. Each requested nonempty margin keeps at least
one grid cell. A budget too small for those margins and the observation
raises an error before encoding. The latent box uses `y1, x1, y2, x2` in
the working grid. OACA context and full-video storage also depend on the
video length. The spatial limit alone cannot guarantee a GPU memory bound.

[The sampler](../inference/hierarchical.py) uses
[JointConfig and JointSchedule](../hicod/schedule.py) throughout.

1. Select the shallowest starting depth whose strided Active set fits
   the 16-frame limit. At depth d, consecutive Active IDs are 2^d apart.
2. Insert the next depth every 8 global steps by default. Initialize the
   generated cells of new frames from Gaussian noise. Keep existing states.
3. Give each latent 30 consecutive updates from its insertion. Standalone
   Stage 1 follows the LTX sigma table. Stage 2 follows a linear schedule.
   Each latent finishes independently and keeps its generated values while
   participating in attention at σ = 0.
4. Predict windows of up to 16 Actives with overlap 4. Blend the overlapping
   velocities with normalized linear weights before the single Euler update.
   Maintain the clean observations throughout.
5. At depth zero all latents are Active. With no inactive reference the
   sampler follows the native path with the current Cooperative weights. Clips with at most 16
   latent frames stay on this path throughout.

The Stage 1 path loads no OACA modules. An OACA checkpoint selects V-only
or QKV through [models/checkpoint.py](../models/checkpoint.py). During
inference a bounded cache reuses static observation projections and RoPE
factors for the same bank, canvas, owner grid, precision and model.
Every CFG branch, step and window starts a fresh R. Each video owns its
cache. After decoding, the [video writer](../inference/video.py)
restores the requested pixel boundaries separately for the observation and
surrounding regions. With `composite_observation_rgb` enabled, it re-reads
the input when needed to retain observation detail at output resolution.
It writes one output frame at a time, using 4:4:4 for odd dimensions.
The MP4 and its YAML record share an output stem. The record includes the
requested canvas, working dimensions, latent box and spatial token count.

## Execution boundaries

- [models/ltx.py](../models/ltx.py) owns the LTX components. The OACA
  checkpoint loader and sampler have no training dataset dependency.
- [training/runtime.py](../training/runtime.py) shares ordered prefetch,
  timing, output locks and publication of matching checkpoint pairs.
- [training/trainer.py](../training/trainer.py) saves and verifies optimizer
  state. [training/validation.py](../training/validation.py) recovers
  pending validation and publishes best checkpoints.
- [training/render.py](../training/render.py) calls the same public
  hierarchical sampler for fixed validation videos. The
  [monitor](../training/monitor.py) reads the resulting run directories.
