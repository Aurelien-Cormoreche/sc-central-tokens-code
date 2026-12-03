"""Stage-2 input modes: crops fed at their own size (as_is) or resized to the model's input (resized)."""
import pytest
import torch

from bench.config import BenchConfig, load_config
from bench.extract.planner import stage_variants
from bench.extract.worker import resize_crops
from bench.report.gates import gate2, parse_variant


@pytest.fixture()
def cfg(tmp_path):
    p = {k: str(tmp_path / k) for k in ("bench_root", "wsi_raw", "wsi_converted", "xenium_processed")}
    return load_config(overrides={"paths": p})


def _with(cfg, inputs=None, tile=None, nucleus=(), readouts=None):
    d = cfg.dump()
    d.pop("source", None)
    if inputs is not None:
        d["stage2"]["inputs"] = inputs
    if tile is not None:
        d["stage2"]["multicell"]["tile_px"] = tile
    d["stage2"]["nucleus_fov_px"] = list(nucleus)
    d["stage2"]["readouts"] = readouts if readouts is not None else (["cls", "central", "nucleus"] if nucleus else None)
    return BenchConfig.model_validate(d)


def test_as_is_variants_are_unchanged(cfg):
    v = stage_variants(_with(cfg, ["as_is"]), "2a", "uni2")
    assert [(x.name, x.n, x.alias, x.crop) for x in v] == [
        ("fov056", 56, None, 56), ("fov112", 112, None, 112), ("fov224", 224, ("1", "native"), 224),
        ("fov448", 448, None, 448)]
    # patch 16: the crop is rounded up to the patch and fed at that size
    assert [(x.name, x.n, x.crop) for x in stage_variants(_with(cfg, ["as_is"]), "2a", "genbio")][0] == ("fov056", 64, 64)


def test_resized_variants_read_the_crop_and_feed_the_model_size(cfg):
    v = {x.name: x for x in stage_variants(_with(cfg, ["as_is", "resized"]), "2a", "uni2")}
    assert list(v) == ["fov056", "fov112", "fov224", "fov448", "fov056_in224", "fov112_in224", "fov448_in224"]
    assert (v["fov056_in224"].n, v["fov056_in224"].crop, v["fov056_in224"].alias) == (224, 56, None)
    assert (v["fov448_in224"].n, v["fov448_in224"].crop) == (224, 448)
    # resized alone: the input-size crop is still the stage-1 file; no patch rounding of the crop
    only = stage_variants(_with(cfg, ["resized"]), "2a", "genbio")
    assert [(x.name, x.n, x.crop, x.alias) for x in only] == [
        ("fov056_in224", 224, 56, None), ("fov112_in224", 224, 112, None), ("fov224", 224, 224, ("1", "native")),
        ("fov448_in224", 224, 448, None)]
    # CONCH (448 px input): resized to 448
    assert [x.name for x in stage_variants(_with(cfg, ["resized"]), "2a", "conch15")][-1] == "fov448"


def test_multicell_variants(cfg):
    c = _with(cfg, ["as_is", "resized"], tile=448)
    assert [(x.name, x.n, x.crop) for x in stage_variants(c, "2b", "uni2")] == [("mc448", 448, 448), ("mc448_in224", 224, 448)]
    c = _with(cfg, ["as_is", "resized"], tile=224)
    assert [(x.name, x.n, x.crop) for x in stage_variants(c, "2b", "uni2")] == [("mc224", 224, 224)]


def test_config_rejects_odd_crops_and_bad_inputs(cfg):
    d = cfg.dump()
    d.pop("source", None)
    d["stage2"]["fov_px"] = [55]
    with pytest.raises(ValueError):
        BenchConfig.model_validate(d)
    d["stage2"]["fov_px"] = [56]
    for bad in ([], ["as_is", "as_is"], ["stretch"]):
        d["stage2"]["inputs"] = bad
        with pytest.raises(ValueError):
            BenchConfig.model_validate(d)


@pytest.mark.parametrize("n,size", [(56, 224), (112, 224), (448, 224), (224, 224), (896, 224)])
def test_resize_keeps_the_cell_at_the_centre(n, size):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (3, n, n, 3), dtype=torch.uint8, generator=g)
    y = resize_crops(x, size)
    assert y.shape == (3, size, size, 3) and y.dtype == torch.uint8
    # mirroring commutes with the resize, in both axes (up to 1 grey level of float rounding when
    # antialiasing): the crop centre (the cell) maps to the image centre
    for d in (1, 2):
        assert (resize_crops(x.flip(d), size).int() - y.flip(d).int()).abs().max() <= 1
    if n == size:
        assert y is x
    # the central 2x2 pixels of the crop land, spread symmetrically, around the centre of the model input
    z = torch.zeros(1, n, n, 3, dtype=torch.uint8)
    z[:, n // 2 - 1:n // 2 + 1, n // 2 - 1:n // 2 + 1] = 255
    img = resize_crops(z, size)[0, :, :, 0].float()
    on = img.nonzero()
    assert (on.min(0).values + on.max(0).values).tolist() == [size - 1, size - 1]
    w = torch.arange(size, dtype=torch.float32)
    assert (img.sum(1) * w).sum() / img.sum() == pytest.approx((size - 1) / 2)
    assert (img.sum(0) * w).sum() / img.sum() == pytest.approx((size - 1) / 2)


def test_downsizing_averages_and_upsizing_interpolates():
    x = torch.zeros(1, 32, 32, 3, dtype=torch.uint8)
    x[:, :, ::4] = 200                                    # one bright column in four
    row = resize_crops(x, 8)[0, 4, 1:-1, 0]               # interior pixels
    assert torch.all(row == 50)                           # antialiased: the local mean (a plain bilinear sample is 0)
    ramp = torch.arange(0, 56, dtype=torch.float32).mul(4).round().to(torch.uint8)   # 0..220 along x
    up = resize_crops(ramp.view(1, 1, 56, 1).expand(1, 56, 56, 3).contiguous(), 224)
    row = up[0, 0, :, 0].float()
    assert row[4:-4].diff().ge(0).all() and abs(row[111:113].mean().item() - 110) <= 1   # monotone, centre value kept


def test_parse_variant():
    assert parse_variant("fov056") == ("fov", 56, None)
    assert parse_variant("fov448_in224") == ("fov", 448, 224)
    assert parse_variant("mc448_in224") == ("mc", 448, 224)
    assert parse_variant("native") is None


def _row(task, variant, score):
    return {"stage": "2a", "scheme": "within", "task": task, "model": "uni2", "readout": "central", "variant": variant,
            "probe": "linear", "frac": None, "seed": None, "n_folds": 3, "macro_f1_present": score}


def test_gate2_reads_both_input_modes(cfg):
    c = _with(cfg, ["as_is", "resized"])
    rows = [_row(t, v, s) for t in ("within:SPLIT", "within:VANNAN")
            for v, s in (("fov056", 0.44), ("fov224", 0.55), ("fov448", 0.53), ("fov056_in224", 0.40),
                         ("fov448_in224", 0.58))]
    g = gate2(c, rows)
    assert g["by_fov"] == {56: pytest.approx(0.44), 224: pytest.approx(0.55), 448: pytest.approx(0.53)}
    # the 224 px crop is the same file in both modes
    assert g["by_fov_resized"] == {56: pytest.approx(0.40), 224: pytest.approx(0.55), 448: pytest.approx(0.58)}
    assert g["input_px"] == 224
    assert g["suggested_tile_px"] == 448                  # 448 resized beats 224
    g = gate2(c, [r for r in rows if "_in" not in r["variant"]])
    assert g["suggested_tile_px"] == 224 and g["by_fov_resized"] == {}


# ── stage2.readouts: which readouts are classified at 2a ──

def _readouts(cfg, readouts, chosen=("uni2", "central")):
    d = cfg.dump()
    d.pop("source", None)
    d["stage2"]["readouts"] = readouts
    d["stage2"]["nucleus_fov_px"] = [448] if "nucleus" in (readouts or []) else []
    d["gate1"]["chosen"] = {"model": chosen[0], "readout": chosen[1]}
    return BenchConfig.model_validate(d)


def test_stage2_readouts_always_include_the_gate1_one_first(cfg):
    from bench.probe.run import stage2_readouts
    assert stage2_readouts(_readouts(cfg, None)) == ["central"]
    assert stage2_readouts(_readouts(cfg, ["cls", "central"])) == ["central", "cls"]
    assert stage2_readouts(_readouts(cfg, ["cls"])) == ["central", "cls"]          # Gate 2 needs the Gate-1 one
    assert stage2_readouts(_readouts(cfg, ["central", "cls"], ("uni2", "cls"))) == ["cls", "central"]


def test_stage2_readouts_validation(cfg):
    for bad in ([], ["cls", "cls"], ["token"]):
        with pytest.raises(ValueError):
            _readouts(cfg, bad)
    d = cfg.dump()
    d.pop("source", None)
    d["readouts"] = ["central"]
    d["gate1"]["chosen"] = {"model": "uni2", "readout": "central"}
    d["stage2"]["nucleus_fov_px"] = []
    d["stage2"]["readouts"] = ["cls", "central"]                                    # the 2a files would lack cls
    with pytest.raises(ValueError, match="not in readouts"):
        BenchConfig.model_validate(d)


def test_classify_2a_plans_every_variant_for_every_readout(cfg, monkeypatch):
    from bench.probe import run
    monkeypatch.setattr(run, "_make_job", lambda c, stage, scheme, m, r, v, s: (stage, m, r, v))
    monkeypatch.setattr(run, "stage2_slides", lambda c, s: s)
    c = _readouts(_with(cfg, ["as_is", "resized"], tile=448), ["cls", "central"])
    names = [v.name for v in stage_variants(c, "2a", "uni2")]
    jobs = run.plan_jobs(c, "2", ["uni2"], [])
    assert jobs[:len(names)] == [("2a", "uni2", "central", v) for v in names]      # Gate-1 readout first
    assert jobs[len(names):2 * len(names)] == [("2a", "uni2", "cls", v) for v in names]
    assert jobs[2 * len(names):] == [("2b", "uni2", "central", "mc448"), ("2b", "uni2", "central", "mc448_in224")]
    # null: the Gate-1 readout alone (what ran before the option existed)
    assert {j[2] for j in run.plan_jobs(_readouts(cfg, None), "2a", ["uni2"], [])} == {"central"}


def test_gate2_reads_the_gate1_readout_only(cfg):
    c = _readouts(_with(cfg, ["as_is", "resized"]), ["cls", "central"])
    rows = [_row(t, v, s) for t in ("within:SPLIT", "within:VANNAN") for v, s in (("fov224", 0.55), ("fov448", 0.53))]
    rows += [{**_row(t, v, s), "readout": "cls"} for t in ("within:SPLIT", "within:VANNAN")
             for v, s in (("fov224", 0.40), ("fov448", 0.70))]                      # CLS would pick 448
    g = gate2(c, rows)
    assert g["by_fov"] == {224: pytest.approx(0.55), 448: pytest.approx(0.53)} and g["suggested_tile_px"] == 224


# ── nucleus readout (stage2.nucleus_fov_px) ──

def test_nucleus_variants_get_their_own_files(cfg):
    from bench.extract.planner import readouts_for
    v = {x.name: x for x in stage_variants(_with(cfg, ["as_is", "resized"], nucleus=[224, 448]), "2a", "uni2")}
    assert v["fov224"].alias is None and v["fov224"].nucleus                     # not the stage-1 file
    assert v["fov448"].nucleus and v["fov448_in224"].nucleus
    assert not v["fov056"].nucleus and not v["fov112_in224"].nucleus
    assert readouts_for(cfg, "2a", True) == ("cls", "central", "nucleus")
    assert readouts_for(cfg, "2a", False) == ("cls", "central") and readouts_for(cfg, "2b", True) == ("central",)
    assert readouts_for(cfg, "1", True) == ("cls", "central")
    # without nucleus at 224, 224 is still the stage-1 file
    v = {x.name: x for x in stage_variants(_with(cfg, ["as_is", "resized"], nucleus=[448]), "2a", "uni2")}
    assert v["fov224"].alias == ("1", "native")


def test_nucleus_config_validation(cfg):
    with pytest.raises(ValueError, match="nucleus_fov_px"):
        _with(cfg, nucleus=[300])                                                  # not a 2a crop size
    with pytest.raises(ValueError, match="nucleus_fov_px is empty"):
        _with(cfg, nucleus=[], readouts=["central", "nucleus"])


def test_classify_plans_nucleus_only_where_stored(cfg, monkeypatch):
    from bench.probe import run
    monkeypatch.setattr(run, "_make_job", lambda c, stage, scheme, m, r, v, s: (stage, m, r, v))
    monkeypatch.setattr(run, "stage2_slides", lambda c, s: s)
    c = _with(cfg, ["as_is", "resized"], nucleus=[224, 448])
    nuc = sorted(j[3] for j in run.plan_jobs(c, "2a", ["uni2"], []) if j[2] == "nucleus")
    assert nuc == ["fov224", "fov448", "fov448_in224"]
