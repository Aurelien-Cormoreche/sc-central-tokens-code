"""Report: cross-cohort transfer (paired per donor, shared classes), training cells per class, CI and s.d. of every
metric."""
import numpy as np
import pytest

from bench.probe.metrics import SCALARS
from bench.report.collect import shared_metrics, summarize_classify, train_counts, transfer


def _slide(cohort, donor, v, k=0, cm=None):
    r = {"slide": f"{cohort}_{donor}_{k}", "cohort": cohort, "donor": donor, **{m: v for m in SCALARS}}
    if cm is not None:
        r["confusion_matrix"] = cm
    return r


def _fold(scheme, task, slides, readout="central", train=(), test_cohorts=None, frac=None, classes=("X", "Y")):
    v = sum(s["macro_f1_present"] for s in slides) / max(len(slides), 1)
    return {"stage": "1" if frac is None else "3", "scheme": scheme, "task": task, "model": "m", "readout": readout,
            "variant": "native", "probe": "linear", "frac": frac, "seed": None,
            "fold": {"train": list(train), "test_cohorts": test_cohorts or []}, "classes": list(classes),
            "test": {m: v for m in SCALARS}, "val": None, "test_slides": slides,
            "test_slide_mean": {m: v for m in SCALARS}}


# confusion matrices: rows true, columns predicted, in the fold's class order
W_A1 = [[8, 1, 1], [2, 8, 0], [1, 0, 9]]        # within, classes X Y Z
X_A1 = [[7, 3], [3, 7]]                          # cross, classes X Y
X_A2 = [[5, 5], [5, 5]]


def _folds():
    return [
        # within A: a1 (label space X Y Z), a2 (X Y; two slides summed: [[10, 0], [0, 10]])
        _fold("within", "within:A", [_slide("A", "a1", 0.9, cm=W_A1)], classes=("X", "Y", "Z")),
        _fold("within", "within:A", [_slide("A", "a2", 1.0, 0, cm=[[6, 0], [0, 4]]), _slide("A", "a2", 1.0, 1, cm=[[4, 0], [0, 6]])]),
        # cross, held-out A (X Y)
        _fold("cross_loco", "cross:A", [_slide("A", "a1", 0.7, cm=X_A1), _slide("A", "a2", 0.5, cm=X_A2)], test_cohorts=["A"]),
        # single: B (X Y) and C (X only) tested on A
        _fold("single_cohort", "single:B", [_slide("A", "a1", 0.9, cm=[[9, 1], [1, 9]]), _slide("A", "a2", 0.9, cm=[[9, 1], [1, 9]])]),
        _fold("single_cohort", "single:C", [_slide("A", "a1", 1.0, cm=[[10]]), _slide("A", "a2", 1.0, cm=[[10]])], classes=("X",)),
    ]


def test_shared_metrics_keep_the_shared_cells_and_classes():
    m = shared_metrics(np.asarray(W_A1, float), ["X", "Y", "Z"], {"X", "Y"})
    # true Z rows dropped; X predicted as Z stays a miss of X. X: tp 8, fn 2, fp 2 -> 0.8; Y: tp 8, fn 2, fp 1 -> 16/19
    assert m["macro_f1_present"] == pytest.approx((0.8 + 16 / 19) / 2)
    assert m["accuracy"] == pytest.approx(16 / 20) and m["balanced_accuracy"] == pytest.approx(0.8)
    # all classes shared: the trainer's definitions (sklearn on the cells the matrix stands for)
    sk = pytest.importorskip("sklearn.metrics")
    y = np.repeat([0, 0, 0, 1, 1, 1, 2, 2, 2], np.ravel(W_A1))
    p = np.repeat([0, 1, 2, 0, 1, 2, 0, 1, 2], np.ravel(W_A1))
    full = shared_metrics(np.asarray(W_A1, float), ["X", "Y", "Z"], {"X", "Y", "Z"})
    assert full["macro_f1_present"] == pytest.approx(sk.f1_score(y, p, average="macro"))
    assert full["weighted_f1"] == pytest.approx(sk.f1_score(y, p, average="weighted"))
    assert full["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(y, p))
    assert full["accuracy"] == pytest.approx(sk.accuracy_score(y, p))


def test_within_minus_cross_on_shared_classes():
    rows = [r for r in transfer(_folds(), metrics=["macro_f1_present"]) if r["kind"] == "within_minus_cross"]
    assert len(rows) == 1
    r = rows[0]
    w1, x1 = (0.8 + 16 / 19) / 2, 0.7         # a1 on X Y (Z dropped from within)
    w2, x2 = 1.0, 0.5                          # a2: the two within slides summed
    assert r["n_donors"] == 2 and r["shared"] == ["X", "Y"] and r["only_a"] == ["Z"] and r["only_b"] == []
    assert r["diff"] == pytest.approx(((w1 - x1) + (w2 - x2)) / 2)
    assert r["a"] == pytest.approx((w1 + w2) / 2) and r["b"] == pytest.approx((x1 + x2) / 2)


def test_best_single_is_the_strongest_paired_competitor():
    rows = [r for r in transfer(_folds(), metrics=["macro_f1_present"]) if r["kind"] == "cross_minus_best_single"]
    r = rows[0]
    # vs B on X Y: cross (0.7, 0.5) - B (0.9, 0.9) = -0.3
    # vs C on X only: cross a1 X: tp 7, fn 3, no fp from shared rows -> 14/17; a2: 10/15; C = 1.0 -> about -0.25
    d_c = ((14 / 17 - 1) + (10 / 15 - 1)) / 2
    assert r["others"]["B"] == pytest.approx(-0.3) and r["others"]["C"] == pytest.approx(d_c)
    assert r["best_single"] == "B" and r["diff"] == pytest.approx(-0.3)   # C scores higher (1.0) but shares one class


def test_train_counts():
    per_slide = {"s1": {"X": 100, "Y": 10, "Z": 5}, "s2": {"X": 50}, "s3": {"X": 1000}}
    f = _fold("within", "within:A", [], train=["s1", "s2"])
    assert train_counts(f, per_slide) == {"X": 150, "Y": 10}             # the fold's classes, its train slides only
    f3 = _fold("within", "within:A", [], train=["s1", "s2"], frac=0.05)
    assert train_counts(f3, per_slide, min_per_class=1) == {"X": 8, "Y": 1}   # round(7.5) = 8; Y: at least 1


def test_summary_has_ci_and_sd_for_every_metric():
    fs = [_fold("within", "within:A", [_slide("A", "a1", 0.8)]), _fold("within", "within:A", [_slide("A", "a2", 0.6)])]
    r = summarize_classify(fs)[0]
    for m in SCALARS:
        assert len(r[f"ci_{m}"]) == 2 and r[f"sd_{m}"] == pytest.approx(0.1414, abs=1e-3)   # folds 0.8, 0.6
    assert r["ci_lo"] == r["ci_macro_f1_present"][0]


def test_donor_cms_sum_each_donors_slides():
    from bench.report.collect import donor_cms
    f = _fold("cross_loco", "cross:A", [_slide("A", "a2", 1.0, 0, cm=[[6, 0], [1, 4]]), _slide("A", "a2", 1.0, 1, cm=[[4, 0], [0, 6]]),
                                        _slide("A", "a1", 0.7, cm=X_A1)], test_cohorts=["A"])
    assert donor_cms(f) == [{"cohort": "A", "donor": "a1", "cm": X_A1}, {"cohort": "A", "donor": "a2", "cm": [[10, 0], [1, 10]]}]
