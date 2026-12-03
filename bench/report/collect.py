"""Collect every result JSON under {bench_root}/results into tidy records for the site and gates.

Classification: one record per fold (stage, scheme, task, model, readout, variant, probe, frac,
seed), plus `summary` rows per task: the task score is the mean over folds of the fold's test
metric (a within-cohort fold = one held-out donor; a cross-cohort fold = one held-out cohort),
with a bootstrap 95% CI over test donors (every metric: ci_{metric}; ci_lo/ci_hi = macro F1 present) and the s.d.
over folds (sd_{metric}).
Per fold: train_counts = training cells per class (manifest class counts of the train slides; Stage-3 subsets by
the subset rule). transfer: within -> cross-cohort and cross -> best single-cohort differences, paired per donor and
scored on the classes both sides share.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from bench.config import BenchConfig
from bench.probe.metrics import SCALARS

KEYS = ("stage", "scheme", "task", "model", "readout", "variant", "probe", "frac", "seed")


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def classify_folds(cfg: BenchConfig) -> List[dict]:
    root = cfg.root / "results"
    out = []
    if not root.exists():
        return out
    for done in root.glob("*/classify/**/_DONE.json"):
        d = done.parent
        for p in sorted(d.glob("fold_*.json")):
            r = _load(p)
            if r:
                r["_path"] = str(p.relative_to(cfg.root))
                out.append(r)
    return out


def genexp_folds(cfg: BenchConfig) -> List[dict]:
    root = cfg.root / "results" / "1" / "genexp"
    out = []
    if not root.exists():
        return out
    for p in root.glob("**/result.json"):
        if (p.parent / "_DONE.json").exists():
            r = _load(p)
            if r:
                out.append(r)
    return out


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 0) -> tuple:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return None, None
    if len(v) == 1:
        return float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _donor_values(folds: List[dict], metric: str) -> List[float]:
    """Per test donor: within -> the fold's pooled value (one donor per fold); otherwise the mean
    over that donor's slides of the per-slide value."""
    if folds and folds[0]["scheme"] == "within":
        return [f["test"][metric] for f in folds]
    by: Dict[str, List[float]] = defaultdict(list)
    for f in folds:
        for s in f.get("test_slides", []):
            if s.get(metric) is not None:
                by[s["donor"]].append(s[metric])
    return [float(np.mean(v)) for v in by.values()]


def summarize_classify(folds: List[dict]) -> List[dict]:
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for f in folds:
        groups[tuple(f.get(k) for k in KEYS)].append(f)
    rows = []
    for key, fs in groups.items():
        row = dict(zip(KEYS, key))
        row["n_folds"] = len(fs)
        for m in SCALARS:
            vals = [f["test"][m] for f in fs]
            row[m] = float(np.mean(vals))
            row[f"val_{m}"] = float(np.mean([f["val"][m] for f in fs if f.get("val")])) if any(f.get("val") for f in fs) else None
            row[f"slide_mean_{m}"] = float(np.nanmean([f["test_slide_mean"][m] for f in fs if f["test_slide_mean"].get(m) is not None])) \
                if any(f["test_slide_mean"].get(m) is not None for f in fs) else None
            row[f"sd_{m}"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            sm = [f["test_slide_mean"][m] for f in fs if f["test_slide_mean"].get(m) is not None]
            row[f"sd_slide_mean_{m}"] = float(np.std(sm, ddof=1)) if len(sm) > 1 else None
            row[f"ci_{m}"] = list(bootstrap_ci(_donor_values(fs, m)))
        lo, hi = bootstrap_ci(_donor_values(fs, "macro_f1_present"))
        row["ci_lo"], row["ci_hi"] = lo, hi
        row["n_donors"] = len(_donor_values(fs, "macro_f1_present"))
        rows.append(row)
    return rows


def train_counts(f: dict, per_slide: Dict[str, Dict[str, int]], min_per_class: int = 1) -> Dict[str, int]:
    """Training cells per class of a fold: the manifest's class counts over its train slides (classified cells, the
    fold's classes); a Stage-3 subset (frac < 1) keeps max(min_per_class, round(frac * n)) of each class."""
    tr = (f.get("fold") or {}).get("train") or []
    n = {c: int(sum(per_slide.get(s, {}).get(c, 0) for s in tr)) for c in f.get("classes") or []}
    frac = f.get("frac")
    if frac is not None and frac < 1:
        n = {c: min(v, max(min_per_class, int(round(frac * v)))) for c, v in n.items()}
    return n


Side = Dict[tuple, tuple]   # (cohort, donor) -> (fold classes, summed test confusion matrix of the donor's slides)


def _donor_cms(fs: List[dict], cohort: str) -> Side:
    """Per test donor of `cohort`: its slides' confusion matrices (rows true, columns predicted; the fold's classes)
    summed. A donor tested by several folds of one side keeps the first fold's."""
    out: Side = {}
    for f in fs:
        cls = tuple(f.get("classes") or [])
        own: Dict[tuple, np.ndarray] = {}
        for s in f.get("test_slides", []):
            if s.get("cohort") == cohort and s.get("confusion_matrix") is not None:
                k = (s["cohort"], s["donor"])
                cm = np.asarray(s["confusion_matrix"], dtype=float)
                own[k] = own[k] + cm if k in own else cm
        for k, cm in own.items():
            out.setdefault(k, (cls, cm))
    return out


def shared_metrics(cm: np.ndarray, classes, shared) -> Dict[str, Optional[float]]:
    """Metrics on the cells whose true class is in `shared`, averaged over the shared classes only. A prediction of a
    class outside `shared` stays an error (a false negative of the true class); same definitions as the trainer's
    classification_metrics (macro_f1_present / balanced accuracy over the classes with cells)."""
    idx = [list(classes).index(c) for c in sorted(shared)]
    rows = cm[idx]
    tp = rows[np.arange(len(idx)), idx]
    support = rows.sum(axis=1)
    fp = rows[:, idx].sum(axis=0) - tp
    denom = 2 * tp + fp + (support - tp)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    present = support > 0
    n = support.sum()
    if not present.any():
        return {m: None for m in SCALARS}
    return {"macro_f1_present": float(f1[present].mean()), "macro_f1": float(f1.mean()),
            "balanced_accuracy": float((tp[present] / support[present]).mean()), "accuracy": float(tp.sum() / n),
            "weighted_f1": float((f1 * support).sum() / n)}


def _compare(a: Side, b: Side, metric: str) -> Optional[dict]:
    """Side a - side b on the donors both test, each donor scored on the classes both sides' label spaces contain."""
    da, db, shared, only_a, only_b = {}, {}, set(), set(), set()
    for k in sorted(set(a) & set(b)):
        (ca, ma), (cb, mb) = a[k], b[k]
        sh = set(ca) & set(cb)
        if not sh:
            continue
        va, vb = shared_metrics(ma, ca, sh)[metric], shared_metrics(mb, cb, sh)[metric]
        if va is None or vb is None:
            continue
        da[k], db[k] = va, vb
        shared |= sh
        only_a |= set(ca) - sh
        only_b |= set(cb) - sh
    if not da:
        return None
    d = [da[k] - db[k] for k in da]
    lo, hi = bootstrap_ci(d)
    return {"diff": float(np.mean(d)), "diff_ci": [lo, hi], "n_donors": len(d),
            "a": float(np.mean(list(da.values()))), "b": float(np.mean(list(db.values()))),
            "shared": sorted(shared), "only_a": sorted(only_a), "only_b": sorted(only_b)}


def transfer(folds: List[dict], metrics=SCALARS) -> List[dict]:
    """Stage-1 cross-cohort transfer per (metric, model, readout, held-out cohort C), on the same test donors and the
    same classes:
      kind "within_minus_cross": within-cohort (leave-one-donor-out in C) - cross-cohort (trained on the other
        cohorts, tested on C)
      kind "cross_minus_best_single": cross-cohort - the best single training cohort T for C (single:T tested on C).
        Each T is compared with cross on the classes the two share; best = the T with the lowest cross - T (picked on
        test). Not the T with the highest score: scores over different class sets are not comparable, and a T sharing
        few classes scores high. others: cross - T for every T.
    Per donor: its slides' confusion matrices summed, restricted to the cells whose true class is in both sides' label
    spaces and scored over those classes (shared_metrics). Mean and bootstrap CI of the difference over donors.
    shared / only_a / only_b: the classes kept, and those only one side has (dropped), over the donors."""
    g: Dict[tuple, List[dict]] = defaultdict(list)
    for f in folds:
        if f["stage"] == "1" and f.get("variant") == "native" and f.get("frac") is None:
            g[(f["scheme"], f["model"], f["readout"])].append(f)
    out = []
    for (scheme, m, r), fs in g.items():
        if scheme != "cross_loco":
            continue
        within, single = g.get(("within", m, r), []), g.get(("single_cohort", m, r), [])
        held = sorted({c for f in fs for c in ((f.get("fold") or {}).get("test_cohorts") or [])})
        for c in held:
            cross = _donor_cms([f for f in fs if c in ((f.get("fold") or {}).get("test_cohorts") or [])], c)
            w = _donor_cms([f for f in within if f["task"] == f"within:{c}"], c)
            cands = {}
            for f in single:
                t = f["task"].split(":", 1)[1]
                if t != c:
                    d = _donor_cms([f], c)
                    if d:
                        cands[t] = d
            for metric in metrics:
                base = {"metric": metric, "model": m, "readout": r, "cohort": c}
                x = _compare(w, cross, metric) if w else None
                if x:
                    out.append({"kind": "within_minus_cross", **base, **x})
                ys = {t: y for t, d in cands.items() for y in [_compare(cross, d, metric)] if y}
                if ys:
                    t = min(ys, key=lambda t: ys[t]["diff"])
                    out.append({"kind": "cross_minus_best_single", **base, "best_single": t, **ys[t],
                                "others": {u: ys[u]["diff"] for u in sorted(ys)}})
    return out


def donor_cms(f: dict) -> List[dict]:
    """Per test donor of a fold: its slides' confusion matrices summed (rows true, columns predicted, the fold's
    classes). The site's comparator resamples these for CIs over donors."""
    out: Dict[tuple, np.ndarray] = {}
    for s in f.get("test_slides", []):
        if s.get("confusion_matrix") is not None:
            k = (s["cohort"], s["donor"])
            cm = np.asarray(s["confusion_matrix"], dtype=np.int64)
            out[k] = out[k] + cm if k in out else cm
    return [{"cohort": c, "donor": d, "cm": cm.tolist()} for (c, d), cm in sorted(out.items())]


def compact_fold(f: dict, train_n: Optional[Dict[str, int]] = None) -> dict:
    """What the site needs from a fold record (per-slide confusion matrices summed per donor)."""
    return {"train_counts": train_n or {}, "donor_cm": donor_cms(f),
        **{k: f.get(k) for k in KEYS}, "fold_key": f["fold"]["key"], "note": f["fold"].get("note", ""),
        "test_cohorts": f["fold"].get("test_cohorts"), "classes": f["classes"], "n": f["n"], "dropped": f["dropped"],
        "best_trial": f["best_trial"], "selected_epoch": f.get("selected_epoch"),
        "test": {k: f["test"][k] for k in (*SCALARS, "per_class_f1", "confusion_matrix", "support")},
        "val": {k: f["val"][k] for k in SCALARS} if f.get("val") else None,
        "slides": [{k: s.get(k) for k in ("slide", "cohort", "donor", "n_cells", "n_dropped_absent_from_train", *SCALARS)}
                   for s in f.get("test_slides", [])],
        "trials": f.get("trials", []),
    }


def summarize_genexp(recs: List[dict]) -> List[dict]:
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for r in recs:
        groups[(r["set"], r["model"], r["readout"])].append(r)
    rows = []
    for (s, m, rd), rs in groups.items():
        row = {"set": s, "model": m, "readout": rd, "n_folds": len(rs)}
        for k in sorted({k for r in rs for k in r["test"]}):
            vals = [r["test"][k] for r in rs if r["test"].get(k) is not None]
            row[k] = float(np.mean(vals)) if vals else None
        lo, hi = bootstrap_ci([r["test"].get("mean_pearson_all") for r in rs])
        row["ci_lo"], row["ci_hi"] = lo, hi
        # per-gene mean over folds (genes differ per fold: grouped by name)
        by_gene: Dict[str, List[float]] = defaultdict(list)
        for r in rs:
            for g in r["per_gene"]:
                if g.get("pearson") is not None and np.isfinite(g["pearson"]):
                    by_gene[g["gene_name"]].append(g["pearson"])
        q = np.array([np.mean(v) for v in by_gene.values()]) if by_gene else np.zeros(0)
        row["gene_quantiles"] = [float(x) for x in np.percentile(q, [5, 25, 50, 75, 95])] if len(q) else None
        rows.append(row)
    return rows


def collect(cfg: BenchConfig) -> dict:
    from bench.utils import read_json
    folds = classify_folds(cfg)
    gx = genexp_folds(cfg)
    per_slide = read_json(cfg.root / "manifest" / "class_counts_by_slide.json", {}) or {}
    mpc = cfg.stage3.min_per_class
    return {"classify_summary": summarize_classify(folds),
            "classify_folds": [compact_fold(f, train_counts(f, per_slide, mpc)) for f in folds],
            "transfer": transfer(folds),
            "genexp_summary": summarize_genexp(gx),
            "genexp_folds": [{k: r[k] for k in ("set", "model", "readout", "fold", "test", "n_genes")} for r in gx]}
