"""Stage-2a nucleus readout: polygons (centroids, the µm -> px fit), the tokens a polygon overlaps, the pooled readout."""
import numpy as np
import pandas as pd
import pytest
import torch

from bench.data.nuclei import centroids, fit_affine, norm_ids, read_polygons, token_lists, with_fallback


def _csr(polys):
    xy = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys]) if polys else np.zeros((0, 2))
    return np.r_[0, np.cumsum([len(p) for p in polys])].astype(np.int64), xy


def _square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_norm_ids():
    assert list(norm_ids([b"GSM9509134_aaab-1", "aaac-1", 17])) == ["aaab-1", "aaac-1", "17"]


def test_centroids():
    off, xy = _csr([_square(0, 0, 2, 2), [(0, 0), (3, 0), (0, 3)], _square(0, 0, 2, 2) + [(0, 0)],
                    [(0, 0), (1, 1), (2, 2)]])                       # last: degenerate (a line)
    c, a = centroids(off, xy)
    assert np.allclose(c[0], [1, 1]) and a[0] == pytest.approx(4)
    assert np.allclose(c[1], [1, 1]) and a[1] == pytest.approx(4.5)
    assert np.allclose(c[2], [1, 1])                                # a repeated closing vertex changes nothing
    assert np.allclose(c[3], [1, 1]) and a[3] == pytest.approx(0)   # vertex mean


def test_fit_affine_recovers_the_transform_despite_outliers():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 5000, size=(5000, 2))                      # µm
    th = np.deg2rad(1.5)
    L = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) / 0.2125
    A_true = np.r_[L, [[120.0, -40.0]]]
    dst = np.c_[src, np.ones(len(src))] @ A_true + rng.normal(0, 2, size=src.shape)   # nucleus vs cell centre
    dst[:250] += rng.uniform(200, 900, size=(250, 2))                 # 5 % wrong matches
    A, res = fit_affine(src, dst)
    assert np.allclose(A, A_true, atol=0.02 * np.abs(A_true).max())
    assert np.median(res) < 3 and 1 / np.sqrt(abs(np.linalg.det(A[:2]))) == pytest.approx(0.2125, rel=1e-3)


def test_read_polygons_groups_vertices_by_cell_in_file_order(tmp_path):
    df = pd.DataFrame({"cell_id": ["b", "b", "a", "b", "a", "a"], "vertex_x": [1, 2, 10, 3, 20, 30],
                       "vertex_y": [0, 0, 0, 0, 0, 0], "label_id": 1})
    p = tmp_path / "nucleus_boundaries.parquet"
    df.to_parquet(p)
    ids, off, xy = read_polygons(p)
    got = {i: xy[off[k]:off[k + 1], 0].tolist() for k, i in enumerate(ids)}
    assert got == {"b": [1, 2, 3], "a": [10, 20, 30]}


def test_token_lists_positive_area_overlap_only():
    # 4 x 4 grid of 8 px tokens on a 32 px crop at origin (0, 0)
    polys = [_square(9, 9, 15, 15),            # inside token (1, 1)
             _square(6, 6, 18, 18),            # rows/cols 0..2
             _square(8, 8, 16, 16),            # exactly token (1, 1): touching its neighbours does not count
             _square(100, 100, 110, 110),      # outside the crop
             [(1, 1), (2, 2)]]                 # not a polygon
    off, xy = _csr(polys)
    rows = np.arange(5)
    z = np.zeros(5)
    ptr, tok = token_lists(off, xy.astype(np.float32), rows, z, z, 32, 32, 8, 4)
    lists = [sorted(tok[ptr[i]:ptr[i + 1]].tolist()) for i in range(5)]
    assert lists[0] == [5]
    assert lists[1] == [0, 1, 2, 4, 5, 6, 8, 9, 10]
    assert lists[2] == [5]
    assert lists[3] == [] and lists[4] == []


def test_token_lists_follow_the_crop_origin_order_and_resize():
    off, xy = _csr([_square(109, 59, 115, 65), _square(17, 17, 23, 23)])
    # crops in another order than the manifest rows; crop 1 at (100, 50)
    ptr, tok = token_lists(off, xy, np.array([1, 0]), np.array([0, 100]), np.array([0, 50]), 32, 32, 8, 4)
    assert tok[ptr[0]:ptr[1]].tolist() == [10] and tok[ptr[1]:ptr[2]].tolist() == [5]   # 17..23 px -> token (2, 2)
    # a 64 px crop resized to 32: tokens cover 16 px of the slide
    ptr, tok = token_lists(off, xy, np.array([1]), np.array([0]), np.array([0]), 64, 32, 8, 4)
    assert tok.tolist() == [5]


def test_with_fallback():
    ptr, tok, cnt = with_fallback(np.array([0, 2, 2, 3]), np.array([1, 2, 7]), np.array([5, 6, 9, 10]))
    assert ptr.tolist() == [0, 2, 6, 7] and tok.tolist() == [1, 2, 5, 6, 9, 10, 7] and cnt.tolist() == [2, 0, 1]


def test_encoder_pools_the_weighted_tokens():
    from bench.config import ModelCfg
    from bench.extract.worker import _pool
    from bench.models.encoders import Encoder

    class Fake(Encoder):
        name = "fake"

        def features(self, x):
            b = x.shape[0]
            t = torch.arange(16 * 3, dtype=torch.float32).view(1, 16, 3).repeat(b, 1, 1) + torch.arange(b).view(b, 1, 1) * 100
            return torch.zeros(b, 2), t

    enc = Fake(ModelCfg(input_px=32, patch=8, batch_size=4, cells_per_s=1), 32, device="cpu")
    ptr, tok, cnt = with_fallback(np.array([0, 2, 2]), np.array([0, 15]), enc._central.numpy())
    lens = np.diff(ptr)
    nuc = {"ptr": ptr, "tok": torch.from_numpy(tok), "row": torch.from_numpy(np.repeat(np.arange(2), lens)),
           "w": torch.from_numpy(np.repeat(1.0 / lens, lens).astype(np.float32))}
    out = enc.encode(torch.zeros(2, 32, 32, 3, dtype=torch.uint8), pool=_pool(nuc, 0, 2, enc))
    t = enc.features(torch.zeros(2, 3, 32, 32))[1]
    assert torch.allclose(out["nucleus"][0], t[0, [0, 15]].mean(0))
    assert torch.allclose(out["nucleus"][1], out["central"][1])     # no nucleus tokens -> the central 2x2
    assert enc.dims["nucleus"] == enc.dims["central"] == 3


def test_why_missing_reports_the_cause(tmp_path):
    import json
    from types import SimpleNamespace
    from bench.data.nuclei import why_missing
    raw = tmp_path / "xenium"
    (raw / "S2_out").mkdir(parents=True)
    (raw / "S2_out" / "nucleus_boundaries.parquet").write_bytes(b"")
    cfg = SimpleNamespace(root=tmp_path / "bench", paths=SimpleNamespace(optional=lambda k: raw),
                          nuclei=SimpleNamespace(sources=["{slide}_out/nucleus_boundaries.parquet"]))
    assert "no nucleus boundaries" in why_missing(cfg, "S1") and "S1_out" in why_missing(cfg, "S1")
    assert why_missing(cfg, "S2").startswith("no result yet") and "S2_out" in why_missing(cfg, "S2")
    assert why_missing(cfg, "S2", "manifest changed").startswith("out of date (manifest changed)")
    st = cfg.root / "status" / "nuclei"
    st.mkdir(parents=True)
    from bench.jobs import status_path
    status_path(cfg, {"kind": "nuclei", "key": "nuclei/S2"}).write_text(json.dumps({"state": "failed", "error": "KeyError: 'vertex_x'\ntrace"}))
    assert why_missing(cfg, "S2") == "job failed: KeyError: 'vertex_x'"
    cfg.paths = SimpleNamespace(optional=lambda k: None)
    assert "XENIUM_OUTPUT_ROOT" in why_missing(cfg, "S1")
