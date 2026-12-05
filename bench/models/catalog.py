"""Torch-free model facts: Hugging Face repos, the weight files each loader reads, input-size rounding.

Imported by the planning / submission / reporting commands, which run on login nodes, where torch's CUDA
libraries do not load ("failed to map segment from shared object"). Keep torch (and anything importing it) out.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional, Tuple

from bench.config import ModelCfg

REPOS = {
    "uni2": "MahmoodLab/UNI2-h",
    "virchow2": "paige-ai/Virchow2",
    "hoptimus1": "bioptimus/H-optimus-1",
    "conch15": "MahmoodLab/conchv1_5",
    "lemon": "aliceblondel/LEMON",
    "genbio": "genbio-ai/genbio-pathfm",
    "tipsv2": "google/tipsv2-l14",        # the size is models.tipsv2.arch (repo_id)
}
TIPSV2_ARCHS = {"b14": "vit_base", "l14": "vit_large", "so400m14": "vit_so400m", "g14": "vit_giant2"}

# Not on Hugging Face: models.<name>.weights is a local checkpoint file (`bench fetch-weights` checks it).
LOCAL = {
    "cellvit": "CellViT-SAM-H-x40-AMP.pth (CellViT++ checkpoints, "
               "https://drive.google.com/drive/folders/1ujtMcxAr5kYYuvnbglfYZZnRH3ZOli79, e.g. `gdown --folder <url>` "
               "where there is internet) into $CELLVIT_CACHE, the folder the repo's CellViT provider reads "
               "(models.cellvit.weights)",
}


def repo_id(name: str, mcfg: ModelCfg) -> str:
    if name == "tipsv2":
        arch = mcfg.arch or "l14"
        if arch not in TIPSV2_ARCHS:
            raise ValueError(f"models.tipsv2.arch must be one of {', '.join(TIPSV2_ARCHS)}, got {arch!r}")
        return f"google/tipsv2-{arch}"
    return REPOS[name]


def round_to_patch(px: int, patch: int, mode: str = "up") -> int:
    f = {"up": math.ceil, "down": math.floor, "nearest": round}[mode]
    return max(1, int(f(px / patch))) * patch


# ── weights in the local Hugging Face cache (`bench fetch-weights`) ──

def weight_spec(name: str, mcfg: ModelCfg) -> Tuple[Optional[list], list]:
    """(files to download, None = the whole repo; files the loaders above read, each a tuple of alternatives).
    timm models read config.json plus model.safetensors or pytorch_model.bin."""
    if name == "conch15":
        return ["pytorch_model_vision.bin"], [("pytorch_model_vision.bin",)]
    if name == "lemon":
        f = f"lemon_{mcfg.arch or 'vits8'}.pth.tar"
        return ["mean_std.json", f], [("mean_std.json",), (f,)]
    if name == "genbio":
        return None, [("config.json",), ("*.safetensors", "*.bin")]
    if name == "tipsv2":
        # the vision tower is built from the repo's own image_encoder.py (no transformers / sentencepiece);
        # modeling_tips.py & co. are only for the model-card reference in `bench smoke`
        return None, [("config.json",), ("image_encoder.py",), ("model.safetensors",)]
    return None, [("config.json",), ("model.safetensors", "pytorch_model.bin")]


def pin_revision(name: str, mcfg: ModelCfg, revs: dict) -> ModelCfg:
    """mcfg with revision = what `bench fetch-weights` recorded (weights_revisions.json), unless the config pins
    one or the record is for another repo / file (e.g. models.tipsv2.arch changed since: rerun fetch-weights).
    For a LOCAL model the "revision" is the file's sha256 prefix, for provenance only."""
    r = revs.get(name) or {}
    if mcfg.revision is not None or not r.get("sha"):
        return mcfg
    if name in LOCAL:
        same = bool(mcfg.weights) and r.get("file") == str(Path(mcfg.weights).resolve())
    else:
        same = r.get("repo", repo_id(name, mcfg)) == repo_id(name, mcfg)
    return mcfg.model_copy(update={"revision": r["sha"]}) if same else mcfg


def file_sha256(path: str, n: int = 16) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()[:n]


def local_weights_problem(name: str, mcfg: ModelCfg) -> Optional[str]:
    """Why the local checkpoint of a LOCAL model can't be used (None = fine)."""
    if not mcfg.weights:
        return f"models.{name}.weights is not set. Download {LOCAL[name]}"
    p = Path(mcfg.weights)
    if not p.is_file():
        return f"{p} not found. Download {LOCAL[name]}"
    return None


def hf_cache_dir() -> Path:
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE)          # $HF_HUB_CACHE, else $HF_HOME/hub


def cached_snapshot(repo: str, revision: Optional[str] = None) -> Optional[Path]:
    """Snapshot folder of `repo` in the local cache, without network: the commit `revision` if it is a sha,
    else the ref `revision` (default main), else -- no revision and no ref -- the only snapshot there is."""
    d = hf_cache_dir() / f"models--{repo.replace('/', '--')}"
    snaps = d / "snapshots"
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
        return snaps / revision if (snaps / revision).is_dir() else None
    ref = d / "refs" / (revision or "main")
    if ref.is_file():
        p = snaps / ref.read_text().strip()
        return p if p.is_dir() else None
    found = [p for p in snaps.iterdir() if p.is_dir()] if snaps.is_dir() and not revision else []
    return found[0] if len(found) == 1 else None


def missing_weight_files(name: str, mcfg: ModelCfg, snap: Optional[Path]) -> list:
    """Required files absent from `snap` (a broken symlink, e.g. from an incomplete copy, counts as absent)."""
    if snap is None:
        return ["not in the cache (or several snapshots and no refs/main: pin models.<name>.revision)"]
    _, req = weight_spec(name, mcfg)
    return [" or ".join(alts) for alts in req if not any(f.exists() for a in alts for f in snap.glob(a))]


def hf_download_command(repo: str, revision: Optional[str], files: Optional[list]) -> str:
    return " ".join(["hf", "download", repo, *(files or [])] + (["--revision", revision] if revision else []))
