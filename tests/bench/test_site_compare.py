"""Site comparator: its confusion-matrix metrics (JavaScript cmStats) match the trainer's definitions (sklearn)."""
import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from bench.report.site import TEMPLATE


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_cmstats_matches_sklearn(tmp_path):
    sk = pytest.importorskip("sklearn.metrics")
    fn = re.search(r"function cmStats\(.*?\n}\n", TEMPLATE.read_text(), re.S).group(0)
    rng = np.random.default_rng(0)
    cases = []
    while len(cases) < 25:
        k = int(rng.integers(3, 8))
        lab = sorted(rng.choice(k, size=int(rng.integers(2, k + 1)), replace=False).tolist())   # the fold's classes
        cm = np.zeros((k, k), int)
        for i in lab:
            if rng.random() > 0.2:                                   # some classes have no test cells
                cm[i, lab] = rng.integers(0, 30, size=len(lab))
        if cm.sum():
            cases.append({"K": k, "lab": lab, "cm": cm.ravel().tolist()})
    js = tmp_path / "check.js"
    js.write_text(fn + "const C = " + json.dumps(cases) + ";\nconsole.log(JSON.stringify(C.map(c => { const r = cmStats("
                  "Float64Array.from(c.cm), c.K, c.lab); return {m: r.m, f1: Array.from(r.f1).map(v => isNaN(v) ? null : v)}; })));")
    out = json.loads(subprocess.run(["node", str(js)], capture_output=True, text=True, check=True).stdout)
    for c, o in zip(cases, out):
        k, lab = c["K"], c["lab"]
        cm = np.array(c["cm"], dtype=np.int64).reshape(k, k)
        loc = {g: i for i, g in enumerate(lab)}
        y = np.array([loc[v] for v in np.repeat(np.repeat(np.arange(k), k), cm.ravel())], dtype=int)
        p = np.array([loc[v] for v in np.repeat(np.tile(np.arange(k), k), cm.ravel())], dtype=int)
        labels = list(range(len(lab)))
        per = sk.f1_score(y, p, average=None, zero_division=0, labels=labels)
        present = np.bincount(y, minlength=len(lab)) > 0
        assert o["m"]["macro_f1_present"] == pytest.approx(per[present].mean())
        assert o["m"]["macro_f1"] == pytest.approx(sk.f1_score(y, p, average="macro", zero_division=0, labels=labels))
        assert o["m"]["weighted_f1"] == pytest.approx(sk.f1_score(y, p, average="weighted", zero_division=0, labels=labels))
        assert o["m"]["accuracy"] == pytest.approx(sk.accuracy_score(y, p))
        assert o["m"]["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(y, p))
        for g, i in loc.items():
            assert (o["f1"][g] is None) == (not present[i])
            if present[i]:
                assert o["f1"][g] == pytest.approx(per[i])
