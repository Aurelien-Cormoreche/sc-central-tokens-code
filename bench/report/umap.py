"""`bench umap`: 2-D UMAPs of the Stage-1 embeddings, one per (model, readout), on one shared cell sample, drawn by
cohort, cell type and tissue.

Cells: per slide, up to `per_slide` labelled cells of the extraction set (manifest), drawn with `seed` -- the same
cells for every model and readout, so the panels compare models on identical inputs. Each slide weighs the same
(a 35-slide cohort gets 35x the cells of a 1-slide one; cells.parquet has the counts).

Per (model, readout): z-score per feature -> PCA (`pcs`) -> UMAP (euclidean, `neighbors`, `min_dist`,
random_state = `seed`: reruns give the same picture; each UMAP is single-threaded, `workers` run side by side).

Tissue = xenium_metadata.csv `tissue_of_origin`, the parenthetical dropped and colon + colon/rectum merged.

Figures are small multiples: every panel draws one category's cells in one ink over the grey cloud of all sampled
cells. A 5- or 17-colour scatter can't be read (colours collide, and whatever is drawn last hides the rest); one
category per panel shows where each lands without a legend.
  by_{cohort|cell_type|tissue}__{readout}.png   rows = models, columns = categories (same axes along a row)
  models/{model}__{readout}.png                 one model: every category of the three keys

Outputs in {bench_root}/analysis/umap/ (or `out`):
  cells.parquet                   the sample: slide, cohort, donor, tissue, cell_type, manifest row
  coords/{model}__{readout}.npz   UMAP coordinates in cells.parquet order + parameters. Reused while the sample and
                                  the parameters are unchanged and the embedding files are the same (size, mtime);
                                  kept and used when the embeddings have since been deleted. force=True recomputes.
  figures/
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from bench import REPO
from bench.config import BenchConfig, stable_hash
from bench.registry import Slide, class_names
from bench.utils import LOG, Timer, atomic_path, print_table

KEYS = ("cohort", "cell_type", "tissue")
KEY_LABEL = {"cohort": "cohort", "cell_type": "cell type", "tissue": "tissue"}
MODEL_LABEL = {"uni2": "UNI2-h", "virchow2": "Virchow2", "hoptimus1": "H-optimus-1", "conch15": "CONCH v1.5",
               "lemon": "LEMON", "genbio": "GenBio-PathFM", "tipsv2": "TIPSv2", "cellvit": "CellViT-SAM-H"}
TISSUE_MERGE = {"colon": "colon/rectum"}       # 10X: five colon slides and one colorectal one
NO_TISSUE = "n/a"

# chart ink (light surface)
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
CLOUD, HIGHLIGHT = "#dcdbd4", "#2a78d6"


def out_dir(cfg: BenchConfig) -> Path:
    return cfg.root / "analysis" / "umap"


# ── the cell sample ──

def tissue_of(slides: Sequence[str], path: Optional[Path] = None) -> Dict[str, str]:
    """slide -> tissue from xenium_metadata.csv (folder names there end in _out)."""
    path = path or REPO / "xenium_metadata.csv"
    meta: Dict[str, str] = {}
    if path.exists():
        for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
            t = re.sub(r"\s*\(.*\)\s*$", "", (r.get("tissue_of_origin") or "").strip()).lower()
            meta[re.sub(r"_out$", "", r["xenium_folder"])] = TISSUE_MERGE.get(t, t) or NO_TISSUE
    out = {s: meta.get(s, NO_TISSUE) for s in slides}
    missing = [s for s, t in out.items() if t == NO_TISSUE]
    if missing:
        LOG.warning("no tissue in %s for %d slide(s): %s", path.name, len(missing), ", ".join(missing[:5]))
    return out


def sample_cells(cfg: BenchConfig, slides: List[Slide], per_slide: int, seed: int) -> pd.DataFrame:
    """Up to per_slide labelled extraction cells per slide (manifest rows, sorted), the same for every model."""
    from bench.data.manifest import load_cells
    from bench.extract.planner import slides_manifest
    sm = slides_manifest(cfg)
    tissue = tissue_of([s.slide for s in slides])
    parts, hashes = [], []
    for s in slides:
        df = load_cells(cfg, s.slide, ["label", "extract", "labelled"])
        df = df[df["extract"] & df["labelled"]]
        rng = np.random.default_rng([seed, zlib.crc32(s.slide.encode())])
        rows = np.sort(rng.choice(df.index.to_numpy(), size=min(per_slide, len(df)), replace=False))
        parts.append(pd.DataFrame({"slide": s.slide, "cohort": s.cohort, "donor": s.donor, "tissue": tissue[s.slide],
                                   "cell_type": df.loc[rows, "label"].to_numpy(), "mrow": rows.astype(np.int64)}))
        hashes.append((s.slide, str(sm.loc[s.slide, "hash"])))
    cells = pd.concat(parts, ignore_index=True)
    cells.attrs["hash"] = stable_hash({"slides": hashes, "per_slide": per_slide, "seed": seed})
    return cells


# ── embeddings of the sample ──

def embedding_files(cfg: BenchConfig, model: str, readout: str, slides: Sequence[str]) -> Tuple[List[Path], List[str]]:
    """Stage-1 files of the model and the slides whose file is missing or invalid."""
    from bench.extract import planner
    from bench.extract.store import is_valid
    paths, bad = [], []
    for s in slides:
        p = planner.resolve_path(cfg, "1", model, "native", s)
        rows, h = planner.expected(cfg, "1", s)
        ok, why = is_valid(p, rows, h, (readout,))
        if not ok:
            bad.append(f"{s}: {why}")
        paths.append(p)
    return paths, bad


def files_fingerprint(paths: Sequence[Path]) -> str:
    return stable_hash([(p.parent.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths])


def read_rows(path: Path, key: str, mrows: np.ndarray, batch: int = 1024) -> np.ndarray:
    """float32 rows of dataset `key` for these manifest rows, in their order.

    A sparse sample (the usual case: 1000 of ~150k cells) is read row by row: the store's datasets are uncompressed,
    so HDF5 reads just those rows instead of the whole 4096-row chunks (GenBio cls: ~1 GB instead of ~140 GB over
    all slides). A dense sample is read chunk by chunk."""
    import h5py
    with h5py.File(path, "r") as f:
        mr = f["manifest_row"][()]
        order = np.argsort(mr, kind="stable")
        loc = np.clip(np.searchsorted(mr, mrows, sorter=order), 0, len(mr) - 1)
        pos = order[loc]
        if not np.array_equal(mr[pos], mrows):
            raise RuntimeError(f"{path}: {int((mr[pos] != mrows).sum())} sampled cells are not in the file")
        d = f[key]
        out = np.empty((len(mrows), d.shape[1]), dtype=np.float32)
        srt = np.argsort(pos)
        ps = pos[srt]                                         # increasing, as h5py's point selection needs
        if len(ps) * 8 < d.shape[0] or not d.chunks:
            for i in range(0, len(ps), batch):
                out[srt[i:i + batch]] = d[ps[i:i + batch]]
        else:
            step = d.chunks[0]
            for b in np.unique(ps // step):
                a = int(b) * step
                i0, i1 = np.searchsorted(ps, [a, a + step])
                out[srt[i0:i1]] = d[a:a + step][ps[i0:i1] - a]
    return out


def compute_one(job: dict) -> dict:
    """Load the sample, z-score, PCA, UMAP; write coords. Runs in a worker process (plain inputs only)."""
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    from sklearn.decomposition import PCA
    t = Timer()
    key = f"embeddings_{job['readout']}"
    with ThreadPoolExecutor(max_workers=8) as ex:
        blocks = list(ex.map(lambda pr: read_rows(Path(pr[0]), key, np.asarray(pr[1], dtype=np.int64)),
                             zip(job["paths"], job["mrows"])))
    x = np.concatenate(blocks)
    del blocks
    t_load = t()
    x -= x.mean(0)
    sd = np.sqrt(np.einsum("ij,ij->j", x, x, dtype=np.float64) / len(x)).astype(np.float32)   # no (n, D) temporary
    x /= np.where(sd > 0, sd, 1.0)
    p = job["params"]
    n_pcs = min(p["pcs"], x.shape[0] - 1, x.shape[1])
    pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=p["seed"], copy=False)
    z = pca.fit_transform(x)
    dim = int(x.shape[1])
    del x
    import umap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # "n_jobs overridden by random_state": intended
        xy = umap.UMAP(n_neighbors=min(p["neighbors"], len(z) - 1), min_dist=p["min_dist"], metric="euclidean",
                       n_components=2, random_state=p["seed"], n_jobs=1, low_memory=True).fit_transform(z)
    meta = {**job["meta"], "dim": dim, "pcs_used": n_pcs, "pca_var": float(pca.explained_variance_ratio_.sum()),
            "seconds": {"load": round(t_load, 1), "total": round(t(), 1)}}
    with atomic_path(job["out"]) as tmp, open(tmp, "wb") as fh:
        np.savez(fh, xy=xy.astype(np.float32), meta=np.array(json.dumps(meta)))
    return meta


def load_coords(path: Path) -> Tuple[np.ndarray, dict]:
    with np.load(path) as z:
        return z["xy"], json.loads(str(z["meta"]))


# ── figures ──

def _categories(cells: pd.DataFrame, key: str, cfg: BenchConfig) -> List[str]:
    present = set(cells[key])
    if key == "cohort":
        return [c for c in cfg.cohorts if c in present]
    if key == "cell_type":
        return [c for c in class_names(cfg) if c in present] + sorted(present - set(class_names(cfg)))
    return list(cells[key].value_counts().index)            # tissue: most cells first


def _sizes(n_all: int, n_cat: int, panel_in: float) -> Tuple[float, float]:
    """Marker areas (pt^2) for the grey cloud and the highlighted cells: smaller as the panel gets more crowded;
    a small category's cells drawn larger so a single slide stays visible."""
    area = (panel_in * 72) ** 2
    bg = float(np.clip(0.35 * area / max(n_all, 1), 0.05, 3.0))
    fg = float(np.clip(0.9 * area / max(n_cat, 1), 0.25, 6.0))
    return bg, max(fg, bg)


def _panel(ax, xy: np.ndarray, mask: np.ndarray, lims, panel_in: float, title: Optional[str]) -> None:
    rng = np.random.default_rng(0)
    bg, fg = _sizes(len(xy), int(mask.sum()), panel_in)
    ax.scatter(xy[:, 0], xy[:, 1], s=bg, c=CLOUD, linewidths=0, rasterized=True)
    sel = xy[mask]
    sel = sel[rng.permutation(len(sel))]
    ax.scatter(sel[:, 0], sel[:, 1], s=fg, c=HIGHLIGHT, linewidths=0, alpha=0.85, rasterized=True)
    ax.set_xlim(lims[0])
    ax.set_ylim(lims[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(SURFACE)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=INK, pad=3)


def _lims(xy: np.ndarray):
    """Square limits (panels are square): UMAP distances read the same along both axes."""
    lo, hi = xy.min(0), xy.max(0)
    c, half = (lo + hi) / 2, 0.53 * float((hi - lo).max() or 1.0)
    return (c[0] - half, c[0] + half), (c[1] - half, c[1] + half)


def _title(cat: str, n: int) -> str:
    return f"{cat}\n{n:,} cells"


def _model_label(name: str, meta: dict) -> str:
    return f"{MODEL_LABEL.get(name, name)}\n{meta['readout']} · {meta['dim']}-d"


def _save(fig, path: Path, formats: Sequence[str], dpi: int) -> List[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in formats:
        p = path.with_suffix(f".{ext}")
        with atomic_path(p) as tmp:
            fig.savefig(tmp, format=ext, dpi=dpi, facecolor=SURFACE, bbox_inches="tight")
        out.append(p)
    return out


def _sample_note(cells: pd.DataFrame, per_slide: int, meta: dict) -> str:
    return (f"{len(cells):,} labelled cells (≤{per_slide:,} per slide, {cells['slide'].nunique()} slides) · "
            f"z-score → PCA {meta['pcs_used']} → UMAP (n_neighbors {meta['neighbors']}, min_dist {meta['min_dist']:g})")


def plot_grid(cells: pd.DataFrame, coords: Dict[str, Tuple[np.ndarray, dict]], key: str, readout: str,
              cfg: BenchConfig, path: Path, formats: Sequence[str], dpi: int, per_slide: int,
              panel_in: float = 1.5) -> List[Path]:
    import matplotlib.pyplot as plt
    cats = _categories(cells, key, cfg)
    vals = cells[key].to_numpy()
    models = list(coords)
    head = 1.0                                   # inches above the panels: title, note, column titles
    w, h = panel_in * len(cats), panel_in * len(models) + head
    fig, axes = plt.subplots(len(models), len(cats), figsize=(w, h), squeeze=False,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.04, "left": 0.0, "right": 1.0, "bottom": 0.0,
                                          "top": 1 - head / h})
    fig.patch.set_facecolor(SURFACE)
    for i, m in enumerate(models):
        xy, meta = coords[m]
        lims = _lims(xy)
        for j, c in enumerate(cats):
            mask = vals == c
            _panel(axes[i, j], xy, mask, lims, panel_in, _title(c, int(mask.sum())) if i == 0 else None)
        axes[i, 0].set_ylabel(_model_label(m, meta), rotation=0, ha="right", va="center", fontsize=8.5,
                              color=INK, labelpad=6)
    first = next(iter(coords.values()))[1]
    fig.text(0.5, 1 - 0.16 / h, f"Stage-1 {readout} embeddings by {KEY_LABEL[key]}: each panel = one "
             f"{KEY_LABEL[key]} (blue) over all sampled cells (grey)", ha="center", va="center", fontsize=11, color=INK)
    fig.text(0.5, 1 - 0.40 / h, _sample_note(cells, per_slide, first), ha="center", va="center", fontsize=8,
             color=INK_2)
    try:
        return _save(fig, path, formats, dpi)
    finally:
        plt.close(fig)


def plot_model(cells: pd.DataFrame, xy: np.ndarray, meta: dict, model: str, cfg: BenchConfig, path: Path,
               formats: Sequence[str], dpi: int, per_slide: int, panel_in: float = 1.9, ncols: int = 6) -> List[Path]:
    import matplotlib.pyplot as plt
    blocks = [(k, _categories(cells, k, cfg)) for k in KEYS]
    ncols = min(ncols, max(len(c) for _, c in blocks))
    rows = [math.ceil(len(c) / ncols) for _, c in blocks]
    head = 0.7                                   # inches for the title
    gap = 0.45                                   # block header (block name + column titles), in panel heights
    fig = plt.figure(figsize=(panel_in * ncols, head + panel_in * (sum(rows) + gap * len(blocks))))
    fig.patch.set_facecolor(SURFACE)
    subs = fig.subfigures(len(blocks) + 1, 1, height_ratios=[head / panel_in] + [r + gap for r in rows], hspace=0.0)
    subs[0].patch.set_facecolor(SURFACE)
    subs[0].text(0.5, 0.62, f"{MODEL_LABEL.get(model, model)} · Stage-1 {meta['readout']} readout ({meta['dim']}-d)",
                 ha="center", va="center", fontsize=12, color=INK)
    subs[0].text(0.5, 0.18, _sample_note(cells, per_slide, meta), ha="center", va="center", fontsize=8.5, color=INK_2)
    lims = _lims(xy)
    for sf, (k, cats), r in zip(subs[1:], blocks, rows):
        sf.patch.set_facecolor(SURFACE)
        sf.suptitle(f"by {KEY_LABEL[k]}", x=0.005, ha="left", fontsize=10, color=INK, weight="bold")
        axes = sf.subplots(r, ncols, squeeze=False,
                           gridspec_kw={"wspace": 0.04, "hspace": 0.25, "left": 0.0, "right": 1.0, "bottom": 0.0,
                                        "top": r / (r + gap)})
        vals = cells[k].to_numpy()
        for idx, ax in enumerate(axes.flat):
            if idx >= len(cats):
                ax.set_visible(False)
                continue
            mask = vals == cats[idx]
            _panel(ax, xy, mask, lims, panel_in, _title(cats[idx], int(mask.sum())))
    try:
        return _save(fig, path, formats, dpi)
    finally:
        plt.close(fig)


# ── command ──

def run_umap(cfg: BenchConfig, models: List[str], slides: List[Slide], readouts: Sequence[str], per_slide: int = 1000,
             seed: int = 0, pcs: int = 50, neighbors: int = 15, min_dist: float = 0.3, workers: int = 4,
             force: bool = False, out: Optional[Path] = None, formats: Sequence[str] = ("png",), dpi: int = 200,
             dry_run: bool = False) -> int:
    out = Path(out) if out else out_dir(cfg)
    cells = sample_cells(cfg, slides, per_slide, seed)
    names = [s.slide for s in slides]
    groups = cells.groupby("slide", sort=False)["mrow"]
    mrows = [groups.get_group(s).to_numpy() for s in names]
    params = {"pcs": pcs, "neighbors": neighbors, "min_dist": min_dist, "seed": seed}

    jobs, ready, rows = [], {}, []
    for m in models:
        for r in readouts:
            cpath = out / "coords" / f"{m}__{r}.npz"
            meta = {"model": m, "readout": r, "sample": cells.attrs["hash"], **params}
            prev = load_coords(cpath) if cpath.exists() else None
            same = prev is not None and all(prev[1].get(k) == v for k, v in meta.items())
            paths, bad = embedding_files(cfg, m, r, names)
            if bad:
                if same:
                    ready[(m, r)] = prev
                    state = f"saved UMAP (embeddings not usable now: {len(bad)} slides)"
                else:
                    state = f"SKIP: {len(bad)}/{len(names)} slides not extracted/valid, e.g. {bad[0]}"
            else:
                meta["files"] = files_fingerprint(paths)
                if same and not force and prev[1].get("files") == meta["files"]:
                    ready[(m, r)] = prev
                    state = "saved UMAP"
                else:
                    jobs.append({"paths": [str(p) for p in paths], "mrows": mrows, "readout": r, "params": params,
                                 "meta": meta, "out": str(cpath)})
                    state = "to compute"
            rows.append({"model": m, "readout": r, "state": state})
    print(f"sample: {len(cells):,} cells from {len(names)} slides (≤{per_slide:,} per slide, seed {seed})")
    print_table(rows)
    if dry_run:
        return 0
    if not jobs and not ready:
        print("nothing to plot: no model has complete Stage-1 embeddings (bench status --stage 1)")
        return 1

    out.mkdir(parents=True, exist_ok=True)
    with atomic_path(out / "cells.parquet") as tmp:
        cells.to_parquet(tmp, index=False)
    failed = []
    if jobs:
        import multiprocessing as mp
        LOG.info("computing %d UMAP(s), %d at a time", len(jobs), max(1, min(workers, len(jobs))))
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))), mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(compute_one, j): j for j in jobs}
            for f in as_completed(futs):
                j = futs[f]
                m, r = j["meta"]["model"], j["readout"]
                try:
                    meta = f.result()
                    LOG.info("%s/%s: %d-d -> PCA %d (%.0f%% of the variance) -> UMAP in %.0fs (reading %.0fs)", m, r,
                             meta["dim"], meta["pcs_used"], 100 * meta["pca_var"], meta["seconds"]["total"],
                             meta["seconds"]["load"])
                    ready[(m, r)] = load_coords(Path(j["out"]))
                except Exception as e:                      # one model's failure doesn't lose the others
                    LOG.error("%s/%s failed: %s: %s", m, r, type(e).__name__, e)
                    failed.append(f"{m}/{r}")

    written = []
    fig_dir = out / "figures"
    for r in readouts:
        coords = {m: ready[(m, r)] for m in models if (m, r) in ready}
        if not coords:
            continue
        for k in KEYS:
            written += plot_grid(cells, coords, k, r, cfg, fig_dir / f"by_{k}__{r}", formats, dpi, per_slide)
        for m, (xy, meta) in coords.items():
            written += plot_model(cells, xy, meta, m, cfg, fig_dir / "models" / f"{m}__{r}", formats, dpi, per_slide)
    print(f"\n{len(written)} figure(s) in {fig_dir}")
    for p in written:
        if p.parent == fig_dir:
            print(f"  {p.name}")
    if failed:
        print(f"failed: {', '.join(failed)} (see the log above)")
        return 1
    return 0
