"""Select the observed RGB or crop latent independently of the shared GT and text."""

from pathlib import Path

from training.index import _project, checkpoint_data

SUBSETS = ("121f", "longvideos")
INPUT_SOURCES = ("rgb", "latent")
_DEFAULT_MANIFESTS = {
    "121f": "cache/observations/121f/manifest.jsonl",
    "longvideos": "cache/observations/manifest.jsonl",
}


def input_source(cfg: dict, subset: str) -> str:
    """Archived Stage 2 configs selected cached Long inputs via their manifest."""
    if subset not in SUBSETS:
        raise ValueError(f"Unknown source subset {subset!r}")
    data = cfg.get("data", {})
    modes = data.get("input_source", {})
    if not isinstance(modes, dict):
        raise TypeError("data.input_source must map subset names to rgb or latent")
    cached = subset == "longvideos" and cfg.get("stage") != "stage1" and data.get("source_manifest")
    mode = modes.get(subset, "latent" if cached else "rgb")
    if mode not in INPUT_SOURCES:
        raise ValueError(f"data.input_source.{subset} must be rgb or latent")
    return mode


def source_manifest_for(cfg: dict, subset: str) -> str:
    """Return the configured locator. The index resolves relative paths at the project root."""
    if subset not in SUBSETS:
        raise ValueError(f"Unknown source subset {subset!r}")
    data = cfg.get("data", {})
    if cfg.get("stage") == "stage2" and subset == "longvideos":
        path = data.get("source_manifest")
    else:
        path = data.get("source_manifests", {}).get(subset)
    return _DEFAULT_MANIFESTS[subset] if path is None else path


def check_input_sources(cfg: dict) -> None:
    """Validate source selection without requiring volumes to be mounted during simulation."""
    stage = cfg["stage"]
    subsets = SUBSETS if stage == "stage1" else ("longvideos",)
    data = cfg["data"]
    for field in ("input_source", "source_manifests"):
        if field not in data:
            continue
        values = data[field]
        if field == "source_manifests" and stage == "stage2":
            raise ValueError("Stage 2 uses data.source_manifest for its Long bundle")
        if not isinstance(values, dict) or set(values) - set(subsets):
            raise ValueError(f"data.{field} must be a mapping with keys from {subsets}")
    if stage == "stage1" and "source_manifest" in data:
        raise ValueError("Stage 1 uses data.source_manifests to identify the Short and Long bundles")
    for subset in subsets:
        input_source(cfg, subset)
        path = source_manifest_for(cfg, subset)
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"Expected a nonempty source manifest path for {subset}")
        schema1 = stage == "stage2" and cfg.get("sampling", {}).get("strategy") == "paired_full"
        if schema1 or not Path(path).is_absolute():
            _project(path)


def signature_data(cfg: dict) -> dict:
    """Bind effective input semantics. The inventory binds the contents of each cached slot."""
    data = checkpoint_data(cfg["data"])
    data.pop("input_source", None)
    data.pop("source_manifests", None)
    if cfg.get("stage") == "stage1":
        cached = {subset: "latent" for subset in SUBSETS if input_source(cfg, subset) == "latent"}
        if cached:
            data["input_source"] = cached
        return data

    strategy = cfg.get("sampling", {}).get("strategy", "legacy")
    if strategy == "disjoint_full":
        if input_source(cfg, "longvideos") == "latent":
            # Same portable marker as schema-2 optimizer checkpoints predating explicit source selection.
            data["source_manifest"] = "schema2/manifest"
        else:
            data.pop("source_manifest", None)
            data["input_source"] = {"longvideos": "rgb"}
    return data
