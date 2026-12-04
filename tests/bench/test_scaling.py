"""Stage 3: epochs filled to a minimum size, validation subsets, which (fraction, seed) units run, and the report's
scaling curves (training cells on x, donor CIs, the Stage-1 run as the linear 100% point, saturating fit)."""
from types import SimpleNamespace

import numpy as np
import pytest

from bench.config import load_config
from bench.probe.folds import Prepared, fill_epoch, stage3_val_rows, subset_path
from bench.probe.metrics import SCALARS
from bench.report.collect import cells_to_reach, saturating_fit, scaling


@pytest.fixture()
def cfg(tmp_path):
    p = {k: str(tmp_path / k) for k in ("bench_root", "wsi_raw", "wsi_converted", "xenium_processed")}
    return load_config(overrides={"paths": p, "stage3": {"val_min_cells": 50}})


def test_fill_epoch_repeats_whole_subsets():
    rows = np.array([7, 3, 9, 4])
    out = fill_epoch(rows, 10)
    assert len(out) == 12 and np.array_equal(np.bincount(out), 3 * np.bincount(rows))   # 3 whole copies
    big = np.arange(20)
    assert fill_epoch(big, 10) is big and len(fill_epoch(np.zeros(0, int), 10)) == 0


def _val_setup(n_slides=6, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    slide_idx = rng.integers(0, n_slides, n)
    local = rng.choice(4, size=n, p=[0.7, 0.2, 0.08, 0.02])
    data = SimpleNamespace(slide_names=[f"s{i}" for i in range(n_slides)], slide_idx=slide_idx, mrow=np.arange(n) * 2)
    fold = SimpleNamespace(scheme="within", key="X__d1")
    prep = Prepared(fold, ["A", "B", "C", "D"], np.zeros(0, int), np.arange(n), np.zeros(0, int), local)
    return prep, data


def test_val_subset_keeps_every_slide_and_class_and_the_floor(cfg):
    prep, data = _val_setup()
    pool = prep.val
    v = stage3_val_rows(cfg, prep, data, 0.001, 0)            # 0.1% of 6000 = 6 -> floor 50
    strata = lambda r: set(zip(data.slide_idx[r].tolist(), prep.local[r].tolist()))  # noqa: E731
    assert strata(v) == strata(pool)                           # >= 1 cell per slide x class
    assert 50 <= len(v) < 50 + len(strata(pool))               # the floor, plus the per-stratum minimum
    v2 = stage3_val_rows(cfg, prep, data, 0.2, 0)
    assert abs(len(v2) - 0.2 * len(pool)) < len(strata(pool))
    # saved under the floor's name, reused, different per seed
    assert subset_path(cfg, prep.fold, 0.001, 0, "val50").exists()
    assert np.array_equal(stage3_val_rows(cfg, prep, data, 0.001, 0), v)
    assert not np.array_equal(stage3_val_rows(cfg, prep, data, 0.001, 1), v)
    # the whole validation set at 1.0, or with subsample_val off
    assert np.array_equal(stage3_val_rows(cfg, prep, data, 1.0, 0), pool)
    d = cfg.dump(); d.pop("source", None); d["stage3"]["subsample_val"] = False
    from bench.config import BenchConfig
    assert np.array_equal(stage3_val_rows(BenchConfig.model_validate(d), prep, data, 0.001, 0), pool)


def test_full_fraction_runs_once_and_never_for_the_linear_probe(cfg):
    from bench.probe.run import _units
    fr, seeds = cfg.stage3.fractions, cfg.stage3.seeds
    lin = _units(cfg, {"stage": "3", "probe": "linear"})
    mlp = _units(cfg, {"stage": "3", "probe": "mlp"})
    assert all(f < 1.0 for f, _, _ in lin) and len(lin) == (len(fr) - 1) * len(seeds)
    assert [(f, s) for f, s, _ in mlp if f >= 1.0] == [(1.0, seeds[0])]
    assert _units(cfg, {"stage": "1", "probe": None}) == [(None, None, None)]


def test_fractions_are_sorted_unique_and_in_range(tmp_path):
    p = {k: str(tmp_path / k) for k in ("bench_root", "wsi_raw", "wsi_converted", "xenium_processed")}
    assert load_config(overrides={"paths": p, "stage3": {"fractions": [1.0, 0.01, 0.01, 0.1]}}).stage3.fractions == [0.01, 0.1, 1.0]
    with pytest.raises(Exception):
        load_config(overrides={"paths": p, "stage3": {"fractions": [0.0, 1.0]}})


# ── report ──

def _rec(stage, scheme, task, frac, seed, n_train, donors, probe="linear", sel=3):
    """donors: {donor: score}; within -> one fold per donor, otherwise one fold with every donor's slide."""
    def f(fold_key, slides, score):
        return {"stage": stage, "scheme": scheme, "task": task, "model": "m", "readout": "central", "variant": "native",
                "probe": probe, "frac": frac, "seed": seed, "fold": {"key": fold_key, "train": []}, "classes": ["X"],
                "n": {"train": n_train, "train_pool": 1000, "val": 10, "test": 5}, "selected_epoch": sel,
                "test": {m: score for m in SCALARS}, "test_slide_mean": {"macro_f1_present": score},
                "test_slides": slides}
    if scheme == "within":
        return [f(f"{task}__{d}", [{"cohort": "A", "donor": d, **{m: v for m in SCALARS}}], v) for d, v in donors.items()]
    return [f(task, [{"cohort": "A", "donor": d, **{m: v for m in SCALARS}} for d, v in donors.items()],
              float(np.mean(list(donors.values()))))]


def test_scaling_pools_seeds_per_donor_and_takes_full_data_from_stage1():
    folds = (_rec("3", "within", "within:A", 0.1, 0, 100, {"d1": 0.4, "d2": 0.6})
             + _rec("3", "within", "within:A", 0.1, 1, 100, {"d1": 0.5, "d2": 0.7}, sel=30)
             + _rec("1", "within", "within:A", None, None, 1000, {"d1": 0.8, "d2": 0.9})
             + _rec("1", "within", "within:B", None, None, 1000, {"d3": 0.8}))      # no Stage-3 run: not a curve
    for f in folds:
        if f["stage"] == "1":
            f["frac"], f["seed"] = None, None
    rows = {(r["task"], r["frac"]): r for r in scaling(folds, epochs=30)["rows"]}
    assert set(rows) == {("within:A", 0.1), ("within:A", 1.0)}
    r = rows[("within:A", 0.1)]
    assert r["macro_f1_present"] == pytest.approx(0.55)                      # seeds 0.5, 0.6
    assert r["sd_seed_macro_f1_present"] == pytest.approx(np.std([0.5, 0.6], ddof=1))
    assert r["n_donors"] == 2 and r["n_seeds"] == 2 and r["n_train"] == 100
    lo, hi = r["ci_macro_f1_present"]                                        # donors 0.45, 0.65 (seed means)
    assert 0.45 <= lo <= hi <= 0.65
    assert r["at_last_epoch"] == pytest.approx(0.5)                          # seed 1 stopped at its last epoch
    full = rows[("within:A", 1.0)]
    assert full["source"] == "stage1" and full["macro_f1_present"] == pytest.approx(0.85) and full["n_train"] == 1000


def test_saturating_fit_recovers_the_curve_and_cells_to_reach():
    x = np.geomspace(200, 2e6, 11)
    y = 0.7 - 0.5 * (x / 200) ** -0.4
    ft = saturating_fit(x, y)
    assert ft["a"] == pytest.approx(0.7, abs=2e-3) and ft["alpha"] == pytest.approx(0.4, abs=0.01) and ft["rmse"] < 1e-3
    # 95% of the last point, first crossing interpolated in log x
    target = 0.95 * y[-1]
    n, at_first = cells_to_reach(list(x), list(y), target)
    exact = 200 * (0.5 / (0.7 - target)) ** (1 / 0.4)
    assert not at_first and n == pytest.approx(exact, rel=0.15)
    assert cells_to_reach([1, 10], [0.9, 0.95], 0.5) == (1.0, True)
    assert cells_to_reach([1, 10], [0.1, 0.2], 0.5) == (None, False)
    assert saturating_fit([1, 10, 100], [0.9, 0.5, 0.1]) is None           # decreasing: no b >= 0 fit


def test_scaling_fits_need_five_fractions():
    fr = [0.001, 0.01, 0.1, 0.5]
    folds = [f for i, q in enumerate(fr) for s in (0, 1)
             for f in _rec("3", "cross_loco", "cross:A", q, s, int(q * 1e5), {"d1": 0.7 - 0.3 * q ** -0.2 / 10, "d2": 0.6})]
    folds += [{**f, "frac": None, "seed": None} for f in _rec("1", "cross_loco", "cross:A", None, None, 100000, {"d1": 0.68, "d2": 0.6})]
    out = scaling(folds, epochs=30)
    fits = [f for f in out["fits"] if f["metric"] == "macro_f1_present"]
    assert len(fits) == 1 and fits[0]["n_points"] == 5 and fits[0]["fit"] is not None
    assert fits[0]["full"] == pytest.approx(0.64) and fits[0]["n_full"] == 100000
    folds = [f for f in folds if f["frac"] != 0.001]
    assert [f for f in scaling(folds, epochs=30)["fits"] if f["metric"] == "macro_f1_present"][0]["fit"] is None


def test_adding_a_fraction_keeps_finished_results(cfg, monkeypatch):
    import pandas as pd
    from bench.config import BenchConfig
    from bench.extract import planner
    from bench.probe.run import inputs_hash
    monkeypatch.setattr(planner, "slides_manifest", lambda c: pd.DataFrame({"hash_classify": []}))
    job = {"stage": "3", "scheme": "within", "model": "m", "readout": "central", "variant": "native", "probe": "linear", "slides": []}

    def with_(**kw):
        d = cfg.dump(); d.pop("source", None); d["stage3"].update(kw)
        return BenchConfig.model_validate(d)
    h = inputs_hash(cfg, job)
    assert inputs_hash(with_(fractions=[*cfg.stage3.fractions, 0.3], seeds=[0, 1, 2, 3]), job) == h
    assert inputs_hash(with_(min_rows_per_epoch=1000), job) != h
    assert inputs_hash(with_(val_min_cells=100), job) != h
