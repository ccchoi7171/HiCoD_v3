# HiCoD V3 architecture

The same LTX-2.5 video DiT predicts one velocity for every Active token.
Stage 1 trains mixed-rank LoRA. Stage 2 freezes those weights and equips
each video self-attention block with a local observation readout. Both
stages share the frame clock, canvas layout, native projections and Euler
update. The [OACA guide](stage2.md) gives the attention and loss equations.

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
encodes the resulting sequence with the Temporal Focal Transformer.
For a global set of 24, 32 and 40 the included intervals are 24–28,
28–36 and 36–40. Restricting an existing global set to a window preserves
the assignments determined by the full set.

## Joint denoising

[hicod/dit.py](../hicod/dit.py) orders the window chronologically and uses
local temporal ranks starting at zero for RoPE and keyframe flags. The
original time IDs remain available to the context encoder and to the loss.
Every Active contributes a full canvas of spatial tokens. Observed cells
receive the independently encoded clean crop and timestep zero. Generated
cells receive the Active's own flow timestep.

[hicod/denoising.py](../hicod/denoising.py) constructs the matching noisy
input and target. For a clean latent z and Gaussian noise ε, a generated
cell has input (1 − σ)z + σε and target ε − z. One bidirectional forward
predicts all Active velocities. The training mask covers eligible generated
cells. During sampling, a frame at its waiting threshold keeps its current
state and still participates in attention.

[hicod/oaca.py](../hicod/oaca.py) reads context independently for each
owner. A query combines the current hidden state, position, observed flag
and visible latent. Context enters the native video attention inside the
same block. [hicod/attention.py](../hicod/attention.py) uses one joint
softmax in both modes. V-only changes the values. QKV also contributes
a context score. Native head gates, output projection, text attention,
residuals and FFN stay in place. Per-call attention handlers leave the
loaded model unchanged after the forward.

## Hierarchical inference

[Video I/O](../inference/pipeline.py) aligns the input to the temporal VAE
stride of 8 and spatial stride of 32, prepares the observation crop, encodes
text and releases auxiliary modules as needed. Coordinates on the CLI use
`--observation-position X Y` and `--observation-size HEIGHT WIDTH`. In
latent space the box is ordered as `y1, x1, y2, x2`. Align the canvas,
observation and placement to the spatial grid.

[The sampler](../inference/hierarchical.py) uses
[JointConfig and JointSchedule](../hicod/schedule.py) throughout.

1. Select the shallowest starting depth whose strided Active set fits
   the 16-frame limit. At depth d, consecutive Active IDs are 2^d apart.
2. Insert the next depth every 8 global steps by default. Initialize the
   generated cells of new frames from Gaussian noise. Keep existing states.
3. Give each latent 30 local updates. At the default waiting step 24,
   early frames pause at σ = 0.2. The final six updates finish jointly.
4. Predict windows of up to 16 Actives with overlap 4. Blend the overlapping
   velocities with normalized linear weights before the single Euler update.
   Maintain the clean observations throughout.
5. At depth zero all latents are Active. With no inactive reference the
   sampler follows the native Stage 1 computation. Clips with at most 16
   latent frames stay on this path throughout.

The Stage 1 path loads no OACA modules. An OACA checkpoint selects V-only
or QKV through [models/checkpoint.py](../models/checkpoint.py). During
inference a bounded cache can reuse static context features. Dynamic
readouts always see the current hidden state. The sampler clears its cache
for the next video. After decoding, `composite_observation_rgb` can restore
the resized input pixels. The MP4 and its YAML record share an output stem.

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
