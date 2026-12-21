# Isolated Stage 1 memorization diagnostic

The optional preset selects 75 Short and 25 Long training originals from
distinct source groups. Its manifest records IDs and input file snapshots.
The production media and caches stay in place. Three selected Short videos
serve as a fixed memorization check. Their scores measure training-set fit.

Only Stage 1 is supported by this preset. It never launches OACA training.
The three dense Short validation clips have no non-center observations.
Use the [Stage 2 guide](stage2.md) for held-out OACA diagnostics.

## Inspect a separate experiment

```bash
EXP=outputs/stage1_overfit75_25
python -m training.overfit prepare --experiment "$EXP"
python -m training.overfit check --experiment "$EXP"
python -m training.overfit stage1 --experiment "$EXP" --dry-run
python -m training.monitor --experiment "$EXP"
```

Preparation requires an unused directory and writes a manifest and an isolated
Stage 1 configuration. The dry run makes no optimizer updates. The supervisor
in `training.sequence` is reserved for an explicitly requested memorization run.
Its Stage 1 preset uses three draws per Long original and one per Short.
Keep `last.safetensors`, the paired `.pt` and epoch metrics together for resume.
The preset records decoder errors per video. Its default policy skips individual
failed renders and keeps the FM denominator fixed.
