"""`bench umap`: tissue names, reading the sampled rows by manifest row, and coords + figures from a tiny store."""
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

from bench.report import umap as U


def test_tissue_from_the_metadata(tmp_path):
    got = U.tissue_of(["GSM7990532", "tHIO_EGF", "Xenium_V1_hColon_Cancer_Add_on_FFPE",
                       "Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE", "GSM9509156_breast_breast_B17_B17", "nope"])
    assert got == {"GSM7990532": "lung",
                   "tHIO_EGF": "small intestine",                      # parenthetical (organoid ...) dropped
                   "Xenium_V1_hColon_Cancer_Add_on_FFPE": "colon/rectum",           # colon merged with colon/rectum
                   "Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE": "colon/rectum",
                   "GSM9509156_breast_breast_B17_B17": "breast", "nope": U.NO_TISSUE}


def _store(path, n, d, seed, chunk=64):
    rng = np.random.default_rng(seed)
    mr = rng.permutation(3 * n)[:n]                     # manifest rows: unsorted, with gaps (dropped cells)
    emb = rng.standard_normal((n, d)).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["manifest_row"] = mr
        f.create_dataset("embeddings_cls", data=emb, chunks=(chunk, d))
    return mr, emb


@pytest.mark.parametrize("k", [5, 200])                 # sparse: point reads; dense: chunk reads
def test_read_rows_by_manifest_row(tmp_path, k):
    mr, emb = _store(tmp_path / "e.h5", 300, 8, 0)
    rng = np.random.default_rng(1)
    want = np.sort(rng.choice(mr, k, replace=False))
    got = U.read_rows(tmp_path / "e.h5", "embeddings_cls", want)
    pos = {m: i for i, m in enumerate(mr)}
    assert np.array_equal(got, emb[[pos[m] for m in want]].astype(np.float32))
    with pytest.raises(RuntimeError, match="not in the file"):
        U.read_rows(tmp_path / "e.h5", "embeddings_cls", np.array([10_000]))


def test_coords_and_figures(tmp_path):
    pytest.importorskip("umap")
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    rng = np.random.default_rng(2)
    paths, mrows, parts = [], [], []
    for i, (cohort, tissue) in enumerate([("A", "lung"), ("A", "lung"), ("B", "breast")]):
        p = tmp_path / f"s{i}" / "embeddings_dataset.h5"
        mr, _ = _store(p, 120, 16, 10 + i)
        take = np.sort(rng.choice(mr, 60, replace=False))
        paths.append(str(p))
        mrows.append(take)
        parts.append(pd.DataFrame({"slide": f"s{i}", "cohort": cohort, "donor": f"d{i}", "tissue": tissue,
                                   "cell_type": rng.choice(["Epithelial", "Stromal"], len(take)), "mrow": take}))
    cells = pd.concat(parts, ignore_index=True)
    params = {"pcs": 50, "neighbors": 15, "min_dist": 0.3, "seed": 0}
    meta = U.compute_one({"paths": paths, "mrows": mrows, "readout": "cls", "params": params,
                          "meta": {"model": "m1", "readout": "cls", **params}, "out": str(tmp_path / "c.npz")})
    xy, saved = U.load_coords(tmp_path / "c.npz")
    assert xy.shape == (180, 2) and np.isfinite(xy).all()
    assert saved == json.loads(json.dumps(meta)) and saved["dim"] == 16 and saved["pcs_used"] == 16
    assert saved["pcs"] == 50                                      # the requested value stays the cache key
    cfg = SimpleNamespace(cohorts=["A", "B"], mapping="simplified_broad")
    coords = {"m1": (xy, saved), "m2": (xy[:, ::-1].copy(), {**saved, "model": "m2"})}
    out = U.plot_grid(cells, coords, "tissue", "cls", cfg, tmp_path / "fig" / "by_tissue__cls", ["png", "pdf"], 50, 60)
    out += U.plot_model(cells, xy, saved, "m1", cfg, tmp_path / "fig" / "models" / "m1__cls", ["png"], 50, 60)
    assert [p.name for p in out] == ["by_tissue__cls.png", "by_tissue__cls.pdf", "m1__cls.png"]
    assert all(p.stat().st_size > 1000 for p in out)
    assert U._categories(cells, "tissue", cfg)[0] == "lung"        # most cells first
    assert U._categories(cells, "cell_type", cfg) == ["Epithelial", "Stromal"]
