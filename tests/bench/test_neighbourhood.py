"""Neighbour counts in the crop box, the per-fold neighbourhood table, and the save_predictions done rule."""
import numpy as np
import pytest

from bench.config import load_config
from bench.report.neighbourhood import PURITY_BINS, fold_table, neighbour_counts, purity_bin
from bench.utils import write_json

NAMES = ["A", "B", "C", "Unknown"]


def test_neighbour_counts_box_self_unknown_and_nan():
    pos = np.array([[0, 0], [10, 10], [10, 11], [-10, 0], [0, 30], [np.nan, np.nan], [5, -5]], dtype=float)
    lab = np.array(["A", "B", "A", "Unknown", "C", "B", "weird"])
    c = neighbour_counts(pos, lab, NAMES, np.array([0, 1, 4]), half=10)
    # cell 0: box |dx|,|dy| <= 10 holds cell 1 (B), cell 3 (Unknown), cell 6 ("weird" -> Unknown); itself excluded;
    # cell 2 at dy = 11 is outside; the NaN cell counts for nobody
    assert c[0].tolist() == [0, 1, 0, 2]
    # cell 1: cells 0 (A), 2 (A), 6 (Unknown: |dy| = 15 > 10 -> out)
    assert c[1].tolist() == [2, 0, 0, 0]
    # cell 4 (C) alone: its own count is 0 after excluding itself
    assert c[2].tolist() == [0, 0, 0, 0]


def test_purity_bins():
    b = purity_bin(np.array([np.nan, 0.0, 0.19, 0.2, 0.5, 0.79, 0.8, 1.0]))
    assert [PURITY_BINS[i] for i in b] == ["none", "0-0.2", "0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1", "0.8-1"]


def _fold(pred_rule, n=400, seed=0):
    """One slide, classes A/B (C not in the fold's label space). Each cell's neighbourhood majority is A, B or C."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    maj = rng.integers(0, 3, n)                       # global index into NAMES[:3]
    counts = np.zeros((n, 4), np.int32)
    counts[np.arange(n), maj] = 5
    counts[np.arange(n), y] += 1                      # one neighbour of the cell's own class
    counts[:, 3] = 2                                  # Unknown neighbours: never the majority
    pred = pred_rule(y, maj, rng)
    z = {"classes": np.array(["A", "B"]), "slides": np.array(["s"]), "slide": np.zeros(n, np.int32),
         "mrow": np.arange(n) * 3, "label": y.astype(np.int8), "pred": pred.astype(np.int8),
         "task": np.array("within:X"), "fold_key": np.array("X__d1"),
         "prob": np.eye(2, dtype=np.float16)[pred]}
    rows = np.arange(n) * 3
    return z, (lambda s: (rows, counts)), y, maj, pred


def test_fold_table_pull_when_prediction_follows_the_neighbourhood():
    # predict the neighbourhood majority when it is in the label space, else the true class
    z, feats, y, maj, pred = _fold(lambda y, maj, rng: np.where(maj < 2, maj, y))
    t = fold_table(z, feats, NAMES)
    s = t[["n", "correct", "elig", "to_maj", "elig_perm", "to_maj_perm", "p_maj", "nb_unknown"]].sum()
    assert s["n"] == len(y) and s["correct"] == (pred == y).sum()
    elig = (maj < 2) & (maj != y)
    assert s["elig"] == elig.sum() and s["to_maj"] == elig.sum()          # every eligible cell follows its majority
    assert s["p_maj"] == pytest.approx(elig.sum())
    assert s["to_maj_perm"] / s["elig_perm"] < 0.8                      # shuffled majorities: much less often
    assert s["nb_unknown"] == 2 * len(y)
    assert set(t["true_class"]) == {"A", "B"} and set(t["purity_bin"]) <= set(PURITY_BINS)


def test_fold_table_no_pull_when_prediction_ignores_the_neighbourhood():
    z, feats, y, maj, pred = _fold(lambda y, maj, rng: np.where(rng.random(len(y)) < 0.3, 1 - y, y), n=20000)
    s = fold_table(z, feats, NAMES)[["elig", "to_maj", "elig_perm", "to_maj_perm"]].sum()
    assert s["to_maj"] / s["elig"] == pytest.approx(s["to_maj_perm"] / s["elig_perm"], abs=0.03)


def test_fold_table_rejects_rows_the_manifest_does_not_classify():
    z, _, *_ = _fold(lambda y, maj, rng: y)
    with pytest.raises(SystemExit):
        fold_table(z, lambda s: (np.arange(10), np.zeros((10, 4), np.int32)), NAMES)


@pytest.fixture()
def cfg(tmp_path):
    p = {k: str(tmp_path / k) for k in ("bench_root", "wsi_raw", "wsi_converted", "xenium_processed")}
    return load_config(overrides={"paths": p})


def test_save_predictions_reruns_old_results_once_without_changing_the_hash(cfg, tmp_path):
    from bench.config import BenchConfig
    from bench.probe.run import _unit_done
    job = {"stage": "1", "out": str(tmp_path / "res")}
    write_json(tmp_path / "res" / "_DONE.json", {"inputs_hash": "h", "n_folds": 3})
    assert _unit_done(cfg, job, (None, None, None), "h")
    d = cfg.dump()
    d.pop("source", None)
    d["classify"]["save_predictions"] = ["1"]
    on = BenchConfig.model_validate(d)
    assert not _unit_done(on, job, (None, None, None), "h")              # old result: no prediction files
    assert not _unit_done(on, {**job, "stage": "2a"}, (None, None, None), "x")
    assert _unit_done(on, {**job, "stage": "2a"}, (None, None, None), "h")   # stage not listed: unaffected
    write_json(tmp_path / "res" / "_DONE.json", {"inputs_hash": "h", "n_folds": 3, "predictions": 3})
    assert _unit_done(on, job, (None, None, None), "h")
    from bench.config import without_planning
    assert without_planning(on.dump()["classify"]) == without_planning(cfg.dump()["classify"])
