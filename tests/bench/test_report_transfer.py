"""Report: cross-cohort transfer (paired per donor), training cells per class, CI and s.d. of every metric."""
import pytest

from bench.probe.metrics import SCALARS
from bench.report.collect import summarize_classify, train_counts, transfer


def _slide(cohort, donor, v, k=0):
    return {"slide": f"{cohort}_{donor}_{k}", "cohort": cohort, "donor": donor, **{m: v for m in SCALARS}}


def _fold(scheme, task, slides, readout="central", train=(), test_cohorts=None, frac=None, classes=("X", "Y")):
    v = sum(s["macro_f1_present"] for s in slides) / max(len(slides), 1)
    return {"stage": "1" if frac is None else "3", "scheme": scheme, "task": task, "model": "m", "readout": readout,
            "variant": "native", "probe": "linear", "frac": frac, "seed": None,
            "fold": {"train": list(train), "test_cohorts": test_cohorts or []}, "classes": list(classes),
            "test": {m: v for m in SCALARS}, "val": None, "test_slides": slides,
            "test_slide_mean": {m: v for m in SCALARS}}


def _folds():
    f = []
    # within A: one fold per donor (a1 0.8, a2 0.6 with two slides 0.5 / 0.7)
    f.append(_fold("within", "within:A", [_slide("A", "a1", 0.8)]))
    f.append(_fold("within", "within:A", [_slide("A", "a2", 0.5, 0), _slide("A", "a2", 0.7, 1)]))
    # cross: held-out A (a1 0.7, a2 0.4); held-out B
    f.append(_fold("cross_loco", "cross:A", [_slide("A", "a1", 0.7), _slide("A", "a2", 0.4)], test_cohorts=["A"]))
    f.append(_fold("cross_loco", "cross:B", [_slide("B", "b1", 0.5)], test_cohorts=["B"]))
    # single: trained on B (A donors 0.6 / 0.3), on C (A donors 0.65 / 0.45: best), on A (B donor 0.2)
    f.append(_fold("single_cohort", "single:B", [_slide("A", "a1", 0.6), _slide("A", "a2", 0.3)]))
    f.append(_fold("single_cohort", "single:C", [_slide("A", "a1", 0.65), _slide("A", "a2", 0.45), _slide("B", "b1", 0.3)]))
    f.append(_fold("single_cohort", "single:A", [_slide("B", "b1", 0.2)]))
    return f


def test_within_minus_cross_is_paired_per_donor():
    rows = [r for r in transfer(_folds(), metrics=["macro_f1_present"]) if r["kind"] == "within_minus_cross"]
    assert len(rows) == 1                                     # B has no within-cohort result
    r = rows[0]
    # donors: a1 0.8 - 0.7, a2 mean(0.5, 0.7) - 0.4
    assert r["cohort"] == "A" and r["n_donors"] == 2
    assert r["diff"] == pytest.approx(((0.8 - 0.7) + (0.6 - 0.4)) / 2)
    assert r["a"] == pytest.approx(0.7) and r["b"] == pytest.approx(0.55)
    assert r["diff_ci"][0] <= r["diff"] <= r["diff_ci"][1]


def test_cross_minus_best_single_picks_the_best_training_cohort():
    rows = {r["cohort"]: r for r in transfer(_folds(), metrics=["macro_f1_present"]) if r["kind"] == "cross_minus_best_single"}
    assert rows["A"]["best_single"] == "C"                  # mean 0.55 vs B 0.45; A itself is never a candidate
    assert rows["A"]["diff"] == pytest.approx(((0.7 - 0.65) + (0.4 - 0.45)) / 2)
    assert rows["B"]["best_single"] == "C" and rows["B"]["diff"] == pytest.approx(0.5 - 0.3)


def test_train_counts():
    per_slide = {"s1": {"X": 100, "Y": 10, "Z": 5}, "s2": {"X": 50}, "s3": {"X": 1000}}
    f = _fold("within", "within:A", [], train=["s1", "s2"])
    assert train_counts(f, per_slide) == {"X": 150, "Y": 10}             # the fold's classes, its train slides only
    f3 = _fold("within", "within:A", [], train=["s1", "s2"], frac=0.05)
    assert train_counts(f3, per_slide, min_per_class=1) == {"X": 8, "Y": 1}   # round(7.5) = 8; Y: at least 1


def test_summary_has_ci_and_sd_for_every_metric():
    rows = summarize_classify([f for f in _folds() if f["scheme"] == "within"])
    r = rows[0]
    for m in SCALARS:
        assert len(r[f"ci_{m}"]) == 2 and r[f"sd_{m}"] == pytest.approx(0.1414, abs=1e-3)   # folds 0.8, 0.6
    assert r["ci_lo"] == r["ci_macro_f1_present"][0]
