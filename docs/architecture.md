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

The bank holds one clean visible crop latent per available original time.
New Stage 2 runs use `next_active`. An Active at a with physical depth D
reads observations in [a−2^D, a+2^D], clipped to available original IDs.
The neighboring Active's clean crop may appear in both rows. Its generated
state flows through joint attention only. For example, at gap 8 on a long
clip, owners 24 and 32 read 16–32 and 24–40 respectively. Observation 28
has relative offsets +0.5 and −0.5. Each owner packs its center once and
pools each time's valid spatial cells separately.

The `midpoint` checkpoint policy preserves the original ownership of
inactive observations through the midpoint. Inference builds the rows
before slicing each window. Training uses the physical layout stride,
including when the clock's noise depth or the selected window differs.
The full signed offset is retained when the bank is sparse or a boundary
truncates one side. See the [policy and pooling table](stage2.md#relative-observation-time).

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
5. At depth zero all latents are Active. With `next_active`, each owner
   with a real neighboring observation still updates R and injects context.
   The center and distance-one crops enter at full spatial resolution.
   The `midpoint` path uses only the current Cooperative weights at D0.
   A clip with a single real latent has no peripheral memory.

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
