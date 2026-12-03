"""Xenium nucleus polygons per cell, in extraction px, for the stage-2a nucleus readout (`bench nuclei`).

Source: {paths.xenium_raw}/<nuclei.sources> -- Xenium's nucleus_boundaries.parquet (cell_id, vertex_x, vertex_y, µm).

Mapping to the slide. Polygons are mapped to native slide px by an affine fitted per slide on the cells themselves:
nucleus-polygon centroid (µm) -> the manifest's cell centre (cx, cy, native px), least squares, refitted without the
outliers. No alignment file is involved, and the polygons land in exactly the frame the crops are cut in (whatever
transform made the patch coordinates). Each polygon then follows its cell to where it is read:
x_ext = x_native * scale + (ex - cx * scale) (resampling; `remap` moves).
QC (nuclei/{slide}.json, the npz meta and the 2a h5 attrs): cells with a polygon, the fitted µm/px against the slide's
pixel size, and the distance between nucleus centroid and cell centre (median, p95). The slide fails when too few
cells have a polygon (nuclei.min_matched_frac) or the median distance stays above nuclei.max_median_offset_um.

Output: {bench_root}/nuclei/{slide}.npz -- offsets (rows + 1), xy (V, 2) float32 extraction px, per manifest row
(empty for cells without a polygon), meta (json).

Readout (token_lists): a cell's nucleus tokens are the patch tokens whose footprint overlaps its polygon with positive
area (the definition of the earlier UNI2 field-of-view sweep); the readout is their mean. A cell with no polygon, or
whose polygon overlaps no token, falls back to the central 2x2 tokens (nucleus_tokens = 0 in the h5).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from bench.config import BenchConfig
from bench.utils import LOG, fsync_and_replace, tmp_path_for, write_json

FORMAT = 1


def nuclei_path(cfg: BenchConfig, slide: str) -> Path:
    return cfg.root / "nuclei" / f"{slide}.npz"


def source_path(cfg: BenchConfig, slide: str) -> Path:
    root = cfg.paths.optional("xenium_raw")
    if root is None:
        raise SystemExit("paths.xenium_raw is not set (export XENIUM_OUTPUT_ROOT): the nucleus readout needs Xenium's "
                         "nucleus_boundaries per slide")
    tried = [root / t.format(slide=slide) for t in cfg.nuclei.sources]
    for p in tried:
        if p.exists():
            return p
    raise FileNotFoundError(f"{slide}: no nucleus boundaries; tried " + ", ".join(str(p) for p in tried))


def norm_ids(ids) -> np.ndarray:
    """Cell ids as plain strings, without a sample prefix ("GSM..._aaab-1" -> "aaab-1")."""
    out = []
    for c in ids:
        s = c.decode() if isinstance(c, (bytes, np.bytes_)) else str(c)
        out.append(s.split("_")[-1])
    return np.asarray(out, dtype=object)


def read_polygons(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ids (m,), offsets (m+1,), xy (V, 2) float64 µm): vertices grouped by cell, in file order within a cell."""
    import pandas as pd
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    xcol = next(c for c in df.columns if "vertex_x" in c or c == "x")
    ycol = next(c for c in df.columns if "vertex_y" in c or c == "y")
    codes, uniq = pd.factorize(pd.Series(norm_ids(df["cell_id"].to_numpy())), sort=False)
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=len(uniq))
    xy = np.stack([df[xcol].to_numpy(np.float64)[order], df[ycol].to_numpy(np.float64)[order]], 1)
    return np.asarray(uniq, dtype=object), np.r_[0, np.cumsum(counts)].astype(np.int64), xy


def centroids(offsets: np.ndarray, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Area centroid (shoelace) of each polygon (k, 2), and its absolute area; the vertex mean where the area is ~0."""
    k = len(offsets) - 1
    counts = np.diff(offsets)
    seg = np.repeat(np.arange(k), counts)
    nxt = np.arange(len(xy)) + 1
    nxt[offsets[1:][counts > 0] - 1] = offsets[:-1][counts > 0]          # last vertex -> first of its polygon
    x, y, x2, y2 = xy[:, 0], xy[:, 1], xy[nxt, 0], xy[nxt, 1]
    cr = x * y2 - x2 * y
    a = np.bincount(seg, cr, minlength=k) / 2
    cx = np.bincount(seg, (x + x2) * cr, minlength=k)
    cy = np.bincount(seg, (y + y2) * cr, minlength=k)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.stack([cx / (6 * a), cy / (6 * a)], 1)
        mean = np.stack([np.bincount(seg, x, minlength=k), np.bincount(seg, y, minlength=k)], 1) / counts[:, None]
    flat = ~(np.abs(a) > 1e-12)
    c[flat] = mean[flat]
    return c, np.abs(a)


def fit_affine(src: np.ndarray, dst: np.ndarray, rounds: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares affine src -> dst ((3, 2): dst = [src, 1] @ A), refitted on the points within max(3 x median,
    1) of the previous fit. Returns (A, residuals of every point)."""
    X = np.c_[src, np.ones(len(src))]
    keep = np.ones(len(src), dtype=bool)
    for _ in range(rounds):
        A = np.linalg.lstsq(X[keep], dst[keep], rcond=None)[0]
        res = np.linalg.norm(X @ A - dst, axis=1)
        keep = res <= max(3 * float(np.median(res)), 1.0)
    return A, res


def build_one(cfg: BenchConfig, slide: str, row: dict) -> dict:
    """Polygons of one slide's cells, in extraction px, per manifest row -> nuclei/{slide}.npz (+ QC json)."""
    from bench.data.manifest import load_cells
    from bench.extract.planner import expected
    src = source_path(cfg, slide)
    df = load_cells(cfg, slide, ["cell_id", "cx", "cy", "ex", "ey"])
    n = len(df)
    ids, poff, pxy = read_polygons(src)
    import pandas as pd
    where = pd.Index(ids).get_indexer(norm_ids(df["cell_id"].to_numpy()))
    has = where >= 0
    has[has] = np.diff(poff)[where[has]] >= 3
    cen, area = centroids(poff, pxy)
    m = np.flatnonzero(has)
    has[m[area[where[m]] <= 0]] = False
    m = np.flatnonzero(has)
    frac = len(m) / max(n, 1)
    qc = {"slide": slide, "source": str(src), "cells": n, "with_polygon": int(len(m)), "matched_frac": round(frac, 4)}
    if frac < cfg.nuclei.min_matched_frac:
        raise RuntimeError(f"{slide}: only {len(m)} of {n} cells have a nucleus polygon in {src} ({frac:.1%} < "
                           f"nuclei.min_matched_frac); cell ids e.g. manifest {list(df['cell_id'][:3])}, source {list(ids[:3])}")
    cxy = df[["cx", "cy"]].to_numpy(np.float64)
    A, res = fit_affine(cen[where[m]], cxy[m])
    L = A[:2]
    det = abs(float(np.linalg.det(L)))
    fit_mpp = 1 / math.sqrt(det) if det > 0 else float("nan")
    med_px, p95_px = float(np.median(res)), float(np.percentile(res, 95))
    mpp = row.get("mpp")
    qc.update(fit_um_per_px=round(fit_mpp, 5), slide_um_per_px=None if mpp is None or not np.isfinite(mpp) else float(mpp),
              rotation_deg=round(math.degrees(math.atan2(L[0, 1], L[0, 0])), 3),
              median_offset_px=round(med_px, 3), p95_offset_px=round(p95_px, 3),
              median_offset_um=round(med_px * fit_mpp, 3), p95_offset_um=round(p95_px * fit_mpp, 3))
    if qc["slide_um_per_px"]:
        qc["um_per_px_rel_diff"] = round(fit_mpp / qc["slide_um_per_px"] - 1, 4)
    if not med_px * fit_mpp <= cfg.nuclei.max_median_offset_um:
        raise RuntimeError(f"{slide}: nucleus centroids sit a median {med_px * fit_mpp:.2f} µm from the cell centres "
                           f"after the fit (> nuclei.max_median_offset_um): wrong source file or cell ids? QC: {qc}")
    # every vertex of the matched cells: µm -> native px (fit) -> extraction px at the cell's read position
    s = float(row["scale"])
    counts = np.zeros(n, dtype=np.int64)
    counts[m] = np.diff(poff)[where[m]]
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    gather = np.concatenate([np.arange(poff[w], poff[w + 1]) for w in where[m]]) if len(m) else np.zeros(0, np.int64)
    cell = np.repeat(np.arange(n), counts)
    shift = df[["ex", "ey"]].to_numpy(np.float64) - cxy * s
    xy = ((np.c_[pxy[gather], np.ones(len(gather))] @ A) * s + shift[cell]).astype(np.float32)
    meta = {"format": FORMAT, "manifest_hash": expected(cfg, "1", slide)[1], "rows": n, "scale": s,
            "source": str(src), "source_size": src.stat().st_size, "source_mtime": int(src.stat().st_mtime),
            "affine_um_to_native_px": A.tolist(), "qc": qc}
    out = nuclei_path(cfg, slide)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path_for(out, "nuclei")
    with open(tmp, "wb") as f:
        np.savez(f, offsets=offsets, xy=xy, meta=np.array([json.dumps(meta)]))
    fsync_and_replace(tmp, out)
    write_json(out.with_suffix(".json"), qc)
    LOG.info("%s: %d/%d cells with a nucleus polygon, fit %.4f µm/px, offset median %.2f µm (p95 %.2f)", slide,
             len(m), n, fit_mpp, qc["median_offset_um"], qc["p95_offset_um"])
    return qc


def _meta(p: Path) -> Optional[dict]:
    try:
        with np.load(p, allow_pickle=False) as z:
            return json.loads(str(z["meta"][0]))
    except Exception:
        return None


def is_current(cfg: BenchConfig, slide: str) -> Tuple[bool, str]:
    """The polygons were made for the current manifest and from the source file as it is now."""
    from bench.extract.planner import expected
    p = nuclei_path(cfg, slide)
    meta = _meta(p) if p.exists() else None
    if meta is None:
        return False, "missing"
    if meta.get("format") != FORMAT:
        return False, "format"
    if meta.get("manifest_hash") != expected(cfg, "1", slide)[1]:
        return False, "manifest changed"
    try:
        src = source_path(cfg, slide)
    except (FileNotFoundError, SystemExit):
        return True, "ok (source not reachable to compare)"
    if str(src) != meta.get("source") or src.stat().st_size != meta.get("source_size") \
            or int(src.stat().st_mtime) != meta.get("source_mtime"):
        return False, "source changed"
    return True, "ok"


def load_nuclei(cfg: BenchConfig, slide: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    """(offsets, xy, meta) of a slide; raises when missing or stale (run `bench nuclei`)."""
    ok, why = is_current(cfg, slide)
    if not ok:
        raise SystemExit(f"{slide}: nucleus polygons {why} ({nuclei_path(cfg, slide)}): run `bench nuclei` first")
    with np.load(nuclei_path(cfg, slide), allow_pickle=False) as z:
        return z["offsets"], z["xy"], json.loads(str(z["meta"][0]))


# ── readout ──

def token_lists(offsets: np.ndarray, xy: np.ndarray, rows: np.ndarray, ox: np.ndarray, oy: np.ndarray, crop: int,
                n: int, patch: int, grid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Nucleus tokens of each crop: (ptr (k + 1,), tok (flat row * grid + col)), crop i holding manifest row rows[i]
    at origin (ox[i], oy[i]) (extraction px), crop px resized to n px, patch px tokens on a grid x grid grid. A token
    belongs to the nucleus when its footprint overlaps the polygon with positive area. Cells without a polygon, or
    whose polygon overlaps no token, get an empty list."""
    import shapely
    k = len(rows)
    cnt = (offsets[rows + 1] - offsets[rows]).astype(np.int64)
    sel = np.flatnonzero(cnt >= 3)
    if len(sel) == 0:
        return np.zeros(k + 1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ts = patch * crop / n                                          # token size in extraction px
    vidx = np.concatenate([np.arange(offsets[r], offsets[r + 1]) for r in rows[sel]])
    ring = np.repeat(np.arange(len(sel)), cnt[sel])
    u = (xy[vidx].astype(np.float64) - np.c_[ox[sel], oy[sel]][ring]) / ts   # token units, crop origin at 0
    polys = shapely.polygons(shapely.linearrings(u, indices=ring))
    bad = ~shapely.is_valid(polys)
    if bad.any():
        polys[bad] = shapely.make_valid(polys[bad])
    b = shapely.bounds(polys)
    c0 = np.clip(np.floor(b[:, 0]), 0, grid - 1).astype(np.int64)
    r0 = np.clip(np.floor(b[:, 1]), 0, grid - 1).astype(np.int64)
    c1 = np.clip(np.ceil(b[:, 2]) - 1, 0, grid - 1).astype(np.int64)
    r1 = np.clip(np.ceil(b[:, 3]) - 1, 0, grid - 1).astype(np.int64)
    nc, nr = np.maximum(c1 - c0 + 1, 0), np.maximum(r1 - r0 + 1, 0)
    m = nc * nr
    owner = np.repeat(np.arange(len(sel)), m)
    j = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)        # candidate index within its cell's box
    cc, rr = c0[owner] + j % nc[owner], r0[owner] + j // nc[owner]
    hit = shapely.area(shapely.intersection(shapely.box(cc, rr, cc + 1, rr + 1), polys[owner])) > 1e-9
    per = np.zeros(k, dtype=np.int64)
    np.add.at(per, sel[owner[hit]], 1)
    ptr = np.r_[0, np.cumsum(per)].astype(np.int64)
    return ptr, (rr[hit] * grid + cc[hit]).astype(np.int64)        # owner order == crop order: lists are contiguous


def with_fallback(ptr: np.ndarray, tok: np.ndarray, central: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lists where empty ones are replaced by the central tokens: (ptr, tok, nucleus token count (0 = fallback))."""
    cnt = np.diff(ptr)
    lens = np.where(cnt > 0, cnt, len(central))
    p2 = np.r_[0, np.cumsum(lens)].astype(np.int64)
    t2 = np.empty(p2[-1], dtype=np.int64)
    seg = np.repeat(np.arange(len(cnt)), cnt)
    t2[p2[seg] + np.arange(len(tok)) - ptr[seg]] = tok
    fb = np.flatnonzero(cnt == 0)
    t2[(p2[fb][:, None] + np.arange(len(central))).ravel()] = np.tile(central, len(fb))
    return p2, t2, cnt


# ── jobs (CPU array, like darkspots) ──

def plan_jobs(cfg: BenchConfig, slides, inspect) -> List[dict]:
    from bench.registry import stage2_slides
    jobs = []
    for s in stage2_slides(cfg, slides):
        r = inspect.loc[s.slide].to_dict()
        row = {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items() if k in ("slide", "scale", "mpp")}
        jobs.append({"kind": "nuclei", "key": f"nuclei/{s.slide}", "group": "nuclei", "stage": "2a", "slide": s.slide, "row": row,
                     "n_cells": int(r.get("n_cells", 0) or 0), "est_s": 60 + 2e-4 * float(r.get("n_cells", 0) or 0),
                     "out": str(nuclei_path(cfg, s.slide)), "out_gb": 0.0})
    return jobs


def job_done(cfg: BenchConfig, job: dict) -> bool:
    try:
        return is_current(cfg, job["slide"])[0]
    except (KeyError, SystemExit):
        return False


def _one(args):
    cfg, job = args
    try:
        return job["key"], "done", build_one(cfg, job["slide"], job["row"]), None
    except Exception as e:
        import traceback
        return job["key"], "failed", {}, (f"{type(e).__name__}: {e}", traceback.format_exc()[-4000:])


def run_nuclei_bin(cfg: BenchConfig, jobs: List[dict], device: str = "cpu") -> int:
    """Slides of a bin in a few parallel processes (a 5K slide's boundary table takes a few GB)."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from bench.jobs import set_status
    by_key = {j["key"]: j for j in jobs}
    todo = [j for j in jobs if not job_done(cfg, j)]
    for j in todo:
        set_status(cfg, j, "running")
    failed = 0
    n = max(1, min(len(todo), 4, cfg.slurm.cpus, os.cpu_count() or 1))
    if not todo:
        return 0
    with ProcessPoolExecutor(max_workers=n) as ex:
        for key, state, info, err in ex.map(_one, [(cfg, j) for j in todo]):
            if state == "done":
                set_status(cfg, by_key[key], "done", **info)
            else:
                failed += 1
                LOG.error("%s FAILED: %s", key, err[0])
                set_status(cfg, by_key[key], "failed", error=err[0], traceback=err[1])
    return failed


def why_missing(cfg: BenchConfig, slide: str, state: str = "missing") -> str:
    """Why a slide has no current polygons: its job's last state, else (no file) whether its source file is found."""
    from bench.jobs import get_status
    st = get_status(cfg, {"kind": "nuclei", "key": f"nuclei/{slide}"}) or {}
    if st.get("state") == "failed":
        return "job failed: " + ((st.get("error") or "?").strip().splitlines() or ["?"])[0][:300]
    if st.get("state") == "running":
        return f"job started (SLURM {st.get('slurm_job') or '?'}), no result: running, or killed (bench status --stage 2 -v)"
    if state != "missing":
        return f"out of date ({state}): `bench nuclei` redoes it"
    try:
        src = source_path(cfg, slide)
    except (SystemExit, FileNotFoundError) as e:
        return str(e)
    return f"no result yet: queued, or `bench nuclei` not submitted (source found: {src})"


def qc_table(cfg: BenchConfig, slides) -> List[dict]:
    from bench.registry import stage2_slides
    from bench.utils import read_json
    out = []
    for s in stage2_slides(cfg, slides):
        q = read_json(nuclei_path(cfg, s.slide).with_suffix(".json"))
        ok, why = is_current(cfg, s.slide)
        out.append({"slide": s.slide, "state": "ok" if ok else why, **(q or {}),
                    "detail": "" if ok else why_missing(cfg, s.slide, why)})
    return out
