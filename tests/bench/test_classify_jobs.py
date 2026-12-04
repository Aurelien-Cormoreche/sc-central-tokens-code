"""Classification job planning (time and memory), SLURM kills recorded as failures, stale "running"."""
import os
import signal

import numpy as np
import pytest
import torch

from bench import jobs
from bench.config import load_config
from bench.probe.data import z_stats
from bench.probe.run import streamed_gb
from bench.status import _lost


@pytest.fixture()
def cfg(tmp_path):
    p = {k: str(tmp_path / k) for k in ("bench_root", "wsi_raw", "wsi_converted", "xenium_processed")}
    return load_config(overrides={"paths": p})


def test_streamed_gb_counts_padding_val_and_test_passes(cfg):
    sizes = [(1000, 100, 50), (400, 100, 70)]          # (train, val, test) per fold
    epochs, dim = 3, 4608
    # every epoch: 2 streams padded to the widest (1000) + one val pass per fold; then 2 val + 1 test passes
    rows = epochs * (2 * 1000 + 200) + (2 * 200 + 120)
    assert streamed_gb(cfg, "1", None, sizes, dim, epochs) == pytest.approx(rows * dim * 2 / 1e9)
    # time is proportional to the embedding width: GenBio (4608) streams 12x LEMON (384)
    assert streamed_gb(cfg, "1", None, sizes, 4608, epochs) == pytest.approx(12 * streamed_gb(cfg, "1", None, sizes, 384, epochs))
    assert streamed_gb(cfg, "1", None, [], dim, epochs) == 0.0


def test_streamed_gb_stage3_one_run_per_fraction(tmp_path):
    p = {k: str(tmp_path / k) for k in ("bench_root", "wsi_raw", "wsi_converted", "xenium_processed")}
    cfg = load_config(overrides={"paths": p, "stage3": {"fractions": [0.1, 1.0], "seeds": [0, 1], "min_rows_per_epoch": 300,
                                                       "subsample_val": True, "val_min_cells": 30}})
    sizes = [(1000, 100, 50), (400, 100, 70)]
    epochs, dim = 3, 8
    gb = lambda rows: rows * dim * 2 / 1e9   # noqa: E731
    # linear: 0.1 only (1.0 is the Stage-1 run); per seed, 2 streams filled to 300 rows (100 and 40 unique),
    # val 10% floored at 30 per fold
    assert streamed_gb(cfg, "3", "linear", sizes, dim, epochs) == pytest.approx(gb(2 * (3 * (2 * 300 + 60) + 2 * 60 + 120)))
    # MLP, 4 trials: 0.1 for both seeds, 1.0 once with the whole train and val sets
    f01 = (3 * (300 + 30) + 60 + 50) + (3 * (300 + 30) + 60 + 70)
    f1 = (3 * (1000 + 100) + 200 + 50) + (3 * (400 + 100) + 200 + 70)
    assert streamed_gb(cfg, "3", "mlp", sizes, dim, epochs) == pytest.approx(gb(4 * (2 * f01 + f1)))


def test_genbio_within_estimate_is_hours_not_minutes(cfg):
    # 43 within folds of ~2M train cells (the run that timed out at 37 min with a 0.2 h estimate)
    sizes = [(2_000_000, 150_000, 100_000)] * 43
    gb = streamed_gb(cfg, "1", None, sizes, 4608, cfg.classify.epochs)
    hours = gb / cfg.classify.stream_gb_per_s / 3600
    assert 1.0 < hours < 3.0


def test_z_stats_chunking_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, size=(5000, 16)).astype(np.float32)
    rows = rng.choice(5000, size=3000, replace=False)
    mean, std = z_stats(torch.from_numpy(x), rows, chunk_bytes=8 * 16 * 1024)   # 1024 rows per chunk
    assert np.allclose(mean, x[rows].astype(np.float64).mean(0), atol=1e-5)
    assert np.allclose(std, x[rows].astype(np.float64).std(0) + 1e-8, atol=1e-5)


def test_sigterm_marks_the_running_job_failed(cfg, monkeypatch):
    job = {"kind": "classify", "key": "classify/1/within/m/cls/native", "est_s": 10.0}
    plan = {"plan_id": "p", "bins": [[job]]}

    def runner(c, todo, device):
        jobs.set_status(c, todo[0], "running")
        os.kill(os.getpid(), signal.SIGTERM)       # what SLURM sends at the time limit
        raise AssertionError("not reached")

    monkeypatch.setattr(jobs, "_runner", lambda kind: runner)
    monkeypatch.setattr(jobs, "is_done", lambda c, j: False)
    old = signal.signal(signal.SIGTERM, jobs._on_sigterm)
    try:
        with pytest.raises(jobs.Terminated):
            jobs.run_bin(cfg, plan, 0, device="cpu")
    finally:
        signal.signal(signal.SIGTERM, old)
    st = jobs.get_status(cfg, job)
    assert st["state"] == "failed" and "SIGTERM" in st["error"]


def test_systemexit_in_a_job_is_a_failure_not_a_stuck_running(cfg, monkeypatch):
    from bench.probe import run as probe
    job = {"kind": "classify", "key": "classify/1/within/m/central/native", "est_s": 10.0}
    monkeypatch.setattr(probe, "job_done", lambda c, j: False)

    def boom(c, j, device):
        raise SystemExit("3 embedding file(s) are not ready -- run `bench extract` first")

    monkeypatch.setattr(probe, "run_probe_job", boom)
    assert probe.run_probe_bin(cfg, [job], "cpu") == 1
    st = jobs.get_status(cfg, job)
    assert st["state"] == "failed" and "not ready" in st["error"]


def test_running_without_a_slurm_task_is_lost():
    st = {"state": "running", "slurm_job": "10067433", "task": "4"}
    assert _lost(st, {"10067433_5"})
    assert not _lost(st, {"10067433_4", "10067433_5"})
    assert not _lost(st, None)                                       # no SLURM: can't tell
    assert not _lost({"state": "running", "slurm_job": None, "task": None}, set())   # --local run
    assert _lost({"state": "running", "slurm_job": "77", "task": None}, {"78"})


def test_hours_override_sets_the_time_limit(cfg):
    job = {"kind": "classify", "key": "k", "est_s": 600.0}
    plan = jobs.new_plan(cfg, "classify1", [job], {"unit": "GPU", "mem_gb": 64})
    assert "#SBATCH --time=00:30:00" in jobs.write_sbatch(cfg, plan).read_text()   # 1.5 x 10 min + 15 min
    plan["hours"] = 4
    assert "#SBATCH --time=04:00:00" in jobs.write_sbatch(cfg, plan).read_text()


def test_calibrate_reads_training_rate_from_finished_jobs(cfg):
    from bench.smoke import calibrate
    from bench.utils import write_json
    d = cfg.root / "results" / "1" / "classify" / "within" / "genbio" / "cls" / "native"
    for k, (tr, va, te, ep) in enumerate([(1000, 100, 50, 12), (400, 100, 70, 9)]):
        write_json(d / f"fold_{k}.json", {"model": "genbio", "readout": "cls", "epochs_trained": ep,
                                          "n": {"train": tr, "train_pool": tr, "val": va, "test": te}})
    gb = streamed_gb(cfg, "1", None, [(1000, 100, 50), (400, 100, 70)], 4608, 12)
    write_json(d / "_DONE.json", {"inputs_hash": "h", "n_folds": 2, "seconds": 100.0})        # before timing existed
    d2 = d.parent.parent / "central" / "native"
    write_json(d2 / "_DONE.json", {"seconds": 1.0, "timing": {"train_s": 200.0, "streamed_gb": gb * 4,
                                                                "load_s": 50.0, "load_gb": 10.0}})
    cal = calibrate(cfg, [], from_status=True)["_classify"]
    assert cal["stream_gb_per_s"] == pytest.approx(np.percentile([gb / 100.0, gb * 4 / 200.0], 25), rel=1e-2)
    assert cal["load_gb_per_s"] == pytest.approx(0.2)
