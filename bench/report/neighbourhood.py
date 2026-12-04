"""`bench neighbourhood`: are a probe's errors pulled toward the labels of the cells around the cell?

Needs per-cell test predictions (classify.save_predictions). For every test cell, the neighbours are the other
cells whose extraction position (ex, ey) lies in the crop the model saw: the L-inf box of half-width crop/2
extraction px around the cell's own (ex, ey) -- the crop of `bench/extract`, up to its half-pixel rounding.
Every manifest row counts, dropped ones included (they are still in the image); "Unknown" labels are counted
apart and never form the majority.

Per test cell:
  purity     share of the labelled neighbours that have the cell's own label (none -> bin "none")
  majority   most frequent label among the labelled neighbours (ties -> the first class in name order)
Per (fold, slide, true class, purity bin), summed over cells:
  n, correct
  elig, to_maj            majority in the fold's label space and not the true class; of those, predicted = majority
  elig_perm, to_maj_perm  the same after shuffling the majority labels among the cells of the same slide and true
                          class: what to_maj / elig is when the prediction does not depend on the neighbourhood
                          (beyond the slide and the cell's class)
  p_maj, p_maj_perm       summed predicted probability of the majority class over elig / elig_perm (linear probes)
  nb_labelled, nb_unknown summed neighbour counts
Pull = to_maj / elig - to_maj_perm / elig_perm: how much more often than chance a prediction is the label of the
cell's neighbourhood.

Outputs in {bench_root}/analysis/neighbourhood/: summary.parquet + summary.csv (one row per group above),
features/half{h}/{slide}.npz (neighbour counts per classified cell; reused while the manifest is unchanged).
"""
from __future__ import annotations

import functools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from bench.config import BenchConfig, stable_hash
from bench.registry import UNKNOWN, Slide, class_names
from bench.utils import LOG, atomic_path, read_json

PURITY_EDGES = (0.2, 0.4, 0.6, 0.8)
PURITY_BINS = ("none", "0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1")
SUM_COLS = ("n", "correct", "elig", "to_maj", "elig_perm", "to_maj_perm", "p_maj", "p_maj_perm",
            "nb_labelled", "nb_unknown")


def out_dir(cfg: BenchConfig) -> Path:
    return cfg.root / "analysis" / "neighbourhood"


def features_path(cfg: BenchConfig, slide: str, half: float) -> Path:
    return out_dir(cfg) / "features" / f"half{half:g}" / f"{slide}.npz"


# ── neighbour counts ──

def neighbour_counts(pos: np.ndarray, labels: np.ndarray, names: Sequence[str], query: np.ndarray,
                     half: float) -> np.ndarray:
    """(len(query), len(names)) int32: per query row, the cells of each label whose position lies in the L-inf box
    of half-width `half` around it, the query cell itself excluded. `names[-1]` collects every label not in
    names[:-1]. Rows of `pos` that are not finite count for nobody."""
    from scipy.spatial import cKDTree
    ok = np.isfinite(pos).all(1)
    lab = np.full(len(labels), len(names) - 1, dtype=np.int64)
    for j, c in enumerate(names[:-1]):
        lab[labels == c] = j
    counts = np.zeros((len(query), len(names)), dtype=np.int32)
    qpos = pos[query]
    for j in range(len(names)):
        pts = pos[ok & (lab == j)]
        if len(pts):
            counts[:, j] = cKDTree(pts).query_ball_point(qpos, r=half, p=np.inf, return_length=True, workers=-1)
    own = lab[query]
    self_in = ok[query]
    counts[np.flatnonzero(self_in), own[self_in]] -= 1
    return counts


def _features_key(cfg: BenchConfig, slide: str, half: float, names: Sequence[str]) -> str:
    from bench.extract.planner import slides_manifest
    r = slides_manifest(cfg).loc[slide]
    return stable_hash({"hash": str(r["hash"]), "hash_classify": str(r["hash_classify"]), "mapping": cfg.mapping,
                        "half": half, "names": list(names), "v": 1})


def slide_features(cfg: BenchConfig, slide: str, half: float) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """(manifest rows of the classified cells, sorted; their neighbour counts; label names), cached on disk."""
    from bench.data.manifest import load_cells
    names = class_names(cfg) + [UNKNOWN]
    key = _features_key(cfg, slide, half, names)
    p = features_path(cfg, slide, half)
    if p.exists():
        with np.load(p) as z:
            if str(z["key"]) == key:
                return z["rows"], z["counts"], list(z["names"])
    df = load_cells(cfg, slide, ["label", "ex", "ey", "extract", "labelled"])
    pos = df[["ex", "ey"]].to_numpy(dtype=np.float64)
    rows = np.flatnonzero((df["extract"] & df["labelled"]).to_numpy())
    counts = neighbour_counts(pos, df["label"].astype(str).to_numpy(), names, rows, half)
    with atomic_path(p) as tmp:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, rows=rows, counts=counts, names=np.asarray(names), key=np.asarray(key))
    return rows, counts, names


# ── per fold ──

def purity_bin(purity: np.ndarray) -> np.ndarray:
    """Index into PURITY_BINS (0 = no labelled neighbour)."""
    b = np.digitize(np.nan_to_num(purity, nan=0.0), PURITY_EDGES) + 1
    return np.where(np.isnan(purity), 0, b)


def fold_table(z: Dict[str, np.ndarray], feats, names: Sequence[str], seed: int = 0) -> pd.DataFrame:
    """Summed counts per (slide, true class, purity bin) for one prediction file. `feats(slide)` returns
    (rows, counts) of slide_features."""
    classes = [str(c) for c in z["classes"]]
    k_lab = len(names) - 1
    glob = np.array([list(names).index(c) for c in classes])         # local class -> names index
    local_of = np.full(len(names), -1)
    local_of[glob] = np.arange(len(classes))
    rng = np.random.default_rng(seed)
    probs = z["prob"] if "prob" in z else None
    out = []
    for si, slide in enumerate(str(s) for s in z["slides"]):
        m = np.flatnonzero(z["slide"] == si)
        rows, counts = feats(slide)
        idx = np.searchsorted(rows, z["mrow"][m])
        if (idx >= len(rows)).any() or (rows[np.minimum(idx, len(rows) - 1)] != z["mrow"][m]).any():
            raise SystemExit(f"{slide}: predictions refer to manifest rows the manifest does not classify "
                             "(manifest changed since the probe ran?)")
        c = counts[idx]
        lab_c, unk = c[:, :k_lab], c[:, k_lab]
        y = z["label"][m].astype(np.int64)
        p = z["pred"][m].astype(np.int64)
        n_lab = lab_c.sum(1)
        own = lab_c[np.arange(len(y)), glob[y]]
        purity = np.where(n_lab > 0, own / np.maximum(n_lab, 1), np.nan)
        maj = np.where(n_lab > 0, local_of[lab_c.argmax(1)], -1)
        perm = maj.copy()
        for cl in np.unique(y):
            ix = np.flatnonzero(y == cl)
            perm[ix] = maj[rng.permutation(ix)]
        elig, elig_p = (maj >= 0) & (maj != y), (perm >= 0) & (perm != y)
        d = {"y": y, "bin": purity_bin(purity), "n": np.ones(len(y), np.int64), "correct": p == y,
             "elig": elig, "to_maj": elig & (p == maj), "elig_perm": elig_p, "to_maj_perm": elig_p & (p == perm),
             "nb_labelled": n_lab, "nb_unknown": unk}
        if probs is not None:
            pr = probs[m].astype(np.float32)
            d["p_maj"] = np.where(elig, pr[np.arange(len(y)), np.maximum(maj, 0)], 0.0)
            d["p_maj_perm"] = np.where(elig_p, pr[np.arange(len(y)), np.maximum(perm, 0)], 0.0)
        g = pd.DataFrame(d).groupby(["y", "bin"], as_index=False).sum()
        g.insert(0, "slide", slide)
        out.append(g)
    t = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["slide", "y", "bin", *SUM_COLS])
    t["true_class"] = [classes[i] for i in t.pop("y")]
    t["purity_bin"] = [PURITY_BINS[i] for i in t.pop("bin")]
    for col in SUM_COLS:
        if col not in t:
            t[col] = np.nan
    return t


_WORKER_CFG: Dict[str, BenchConfig] = {}


def _worker_cfg(d: dict) -> str:
    h = stable_hash(d)
    if h not in _WORKER_CFG:
        _WORKER_CFG[h] = BenchConfig.model_validate(d)
    return h


@functools.lru_cache(maxsize=12)
def _cached_features(cfg_key: str, slide: str, half: float):
    rows, counts, _ = slide_features(_WORKER_CFG[cfg_key], slide, half)
    return rows, counts


def _fold_task(args) -> pd.DataFrame:
    cfg_dump, meta, path, half, seed = args
    key = _worker_cfg(cfg_dump)
    names = class_names(_WORKER_CFG[key]) + [UNKNOWN]
    with np.load(path) as zf:
        z = {k: zf[k] for k in zf.files}
    t = fold_table(z, lambda s: _cached_features(key, s, half), names, seed)
    for k, v in reversed(list({**meta, "task": str(z["task"]), "fold_key": str(z["fold_key"]), "half": half}.items())):
        t.insert(0, k, v)
    return t


def _feature_task(args) -> str:
    cfg_dump, slide, half = args
    slide_features(_WORKER_CFG[_worker_cfg(cfg_dump)], slide, half)
    return slide


# ── driver ──

def crop_px(cfg: BenchConfig, job: dict) -> int:
    from bench.extract.planner import stage_variants
    for v in stage_variants(cfg, job["stage"], job["model"]):
        if v.name == job["variant"]:
            return v.crop
    raise KeyError(f"{job['key']}: unknown variant")


def prediction_jobs(cfg: BenchConfig, stages: Sequence[str], models: List[str], slides: List[Slide],
                    schemes: Optional[Sequence[str]] = None) -> Tuple[List[Tuple[dict, List[Path]]], List[str]]:
    """(job, its prediction files) for every planned stage-1/2a classify job that has them; keys of the others."""
    from bench.probe.run import plan_jobs, predictions_path
    found, missing = [], []
    for st in stages:
        if st not in ("1", "2a"):
            raise SystemExit(f"bench neighbourhood: stage {st} not supported (single-cell crops only: 1, 2a)")
        for j in plan_jobs(cfg, st, models, slides):
            if schemes and j["scheme"] not in schemes:
                continue
            d = Path(j["out"])
            done = read_json(d / "_DONE.json") or {}
            n = done.get("predictions")
            files = [predictions_path(d, k) for k in range(n or 0)]
            if not n or n != done.get("n_folds") or not all(f.exists() for f in files):
                missing.append(j["key"])
            else:
                found.append((j, files))
    return found, missing


def run_neighbourhood(cfg: BenchConfig, stages: Sequence[str], models: List[str], slides: List[Slide],
                      schemes: Optional[Sequence[str]] = None, workers: int = 4, dry_run: bool = False) -> int:
    found, missing = prediction_jobs(cfg, stages, models, slides, schemes)
    if missing:
        print(f"{len(missing)} classify job(s) without prediction files (set classify.save_predictions and re-run "
              f"`bench classify`), skipped:\n  " + "\n  ".join(missing[:20]) + ("\n  ..." if len(missing) > 20 else ""))
    tasks, need = [], set()
    cfg_dump = cfg.dump()
    for j, files in found:
        half = crop_px(cfg, j) / 2
        meta = {k: j[k] for k in ("stage", "scheme", "model", "readout", "variant")}
        for k, f in enumerate(files):
            with np.load(f) as z:
                need |= {(str(s), half) for s in z["slides"]}
            tasks.append((cfg_dump, meta, str(f), half, k))
    print(f"{len(found)} job(s), {len(tasks)} prediction file(s), {len(need)} (slide, box) neighbour tables")
    if dry_run or not tasks:
        return 0 if tasks or not missing else 1
    todo = sorted(need)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, s in enumerate(ex.map(_feature_task, [(cfg_dump, s, h) for s, h in todo]), 1):
            if i % 20 == 0 or i == len(todo):
                LOG.info("neighbour tables: %d/%d", i, len(todo))
        parts = []
        for i, t in enumerate(ex.map(_fold_task, tasks), 1):
            parts.append(t)
            if i % 20 == 0 or i == len(tasks):
                LOG.info("prediction files: %d/%d", i, len(tasks))
    from bench.registry import load_slides
    cohort = {s.slide: s.cohort for s in load_slides(cfg)}
    df = pd.concat(parts, ignore_index=True)
    df.insert(df.columns.get_loc("slide") + 1, "cohort", df["slide"].map(cohort))
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    with atomic_path(od / "summary.parquet") as tmp:
        df.to_parquet(tmp, index=False)
    with atomic_path(od / "summary.csv") as tmp:
        df.to_csv(tmp, index=False)
    print(summary_text(df))
    print(od / "summary.parquet")
    return 0


# ── printed summary ──

def _rates(g: pd.DataFrame) -> pd.Series:
    s = g[list(SUM_COLS)].sum()
    low = g[g["purity_bin"].isin(PURITY_BINS[1:3])][["n", "correct"]].sum()
    high = g[g["purity_bin"] == PURITY_BINS[-1]][["n", "correct"]].sum()
    pull = s["to_maj"] / max(s["elig"], 1)
    chance = s["to_maj_perm"] / max(s["elig_perm"], 1)
    return pd.Series({"cells": int(s["n"]), "acc": s["correct"] / max(s["n"], 1),
                      "acc_purity<0.4": low["correct"] / max(low["n"], 1), "acc_purity>0.8": high["correct"] / max(high["n"], 1),
                      "share_purity<0.4": low["n"] / max(s["n"], 1), "to_majority": pull, "chance": chance,
                      "pull": pull - chance})


def summary_text(df: pd.DataFrame) -> str:
    """Per (stage, scheme, variant) x (model, readout), pooled over cells: accuracy by purity and the pull."""
    lines = []
    keys = ["stage", "scheme", "variant"]
    for k, g in df.groupby(keys, sort=False):
        t = pd.DataFrame({mr: _rates(gg) for mr, gg in g.groupby(["model", "readout"])}).T
        t.index.names = ["model", "readout"]
        lines.append(f"\n== stage {k[0]}, {k[1]}, {k[2]} ==")
        lines.append(t.to_string(float_format=lambda x: f"{x:.3f}"))
        if {"cls", "central"} <= set(t.index.get_level_values("readout")):
            dt = t.xs("central", level="readout") - t.xs("cls", level="readout")
            lines.append("central - cls:")
            lines.append(dt[["acc", "acc_purity<0.4", "acc_purity>0.8", "to_majority", "pull"]]
                         .to_string(float_format=lambda x: f"{x:+.3f}"))
    return "\n".join(lines)
