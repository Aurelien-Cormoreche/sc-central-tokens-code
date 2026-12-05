"""CellViT (SAM encoder from a local checkpoint) and TIPSv2 (vision tower from the HF repo's own code): weights,
readouts, the reference paths `bench smoke` compares against, and fetch-weights for a model not on Hugging Face."""
import json
import os
import sys
import textwrap
from functools import partial

import pytest
import torch
import torch.nn as nn

from bench.config import ModelCfg
from bench.models import encoders as E
from bench.models.catalog import LOCAL, local_weights_problem, pin_revision, repo_id
from bench.models.readouts import central_flat
from bench.models.sam_vit import ImageEncoderViT, sam_from_state_dict


def _tiny_sam(img=128, patch=16, dim=64, depth=4, heads=4, window=4, glob=(1, 3), out=32):
    torch.manual_seed(0)
    enc = ImageEncoderViT(img_size=img, patch_size=patch, embed_dim=dim, depth=depth, num_heads=heads,
                          out_chans=out, norm_layer=partial(nn.LayerNorm, eps=1e-6), use_rel_pos=True,
                          window_size=window, global_attn_indexes=glob)
    with torch.no_grad():                    # SAM initialises these at 0: make position matter
        enc.pos_embed.normal_(0, 1.0)
        for n, p in enc.named_parameters():
            if "rel_pos" in n:
                p.normal_(0, 0.5)
    return enc.eval()


@pytest.fixture
def ckpt(tmp_path):
    """A CellViT-style checkpoint: {"arch", "config" (flattened), "model_state_dict" with encoder.* + decoders}."""
    enc = _tiny_sam()
    sd = {f"encoder.{k}": v for k, v in enc.state_dict().items()}
    sd["decoder0.0.weight"] = torch.zeros(2)
    sd["classifier_head.weight"] = torch.zeros(3, 32)
    path = tmp_path / "CellViT-test.pth"
    torch.save({"arch": "CellViTSAM", "model_state_dict": sd,
                "config": {"model.backbone": "SAM-test", "transformations.normalize.mean": [0.6, 0.5, 0.4],
                           "transformations.normalize.std": [0.2, 0.25, 0.3]}}, path)
    return path, enc


def test_sam_shape_from_weights():
    enc = _tiny_sam()
    got = sam_from_state_dict(enc.state_dict())
    assert got.img_size == 128 and len(got.blocks) == 4
    assert [b.window_size for b in got.blocks] == [4, 0, 4, 0]           # global blocks 1 and 3
    assert got.blocks[0].attn.num_heads == 4 and got.neck[0].out_channels == 32
    got.load_state_dict(enc.state_dict(), strict=True)


def test_cellvit_readouts_and_reference(ckpt):
    path, enc = ckpt
    m = E.build_encoder("cellvit", ModelCfg(input_px=64, patch=16, weights=str(path)), device="cpu", precision="fp32")
    assert m.mean == (0.6, 0.5, 0.4) and m.std == (0.2, 0.25, 0.3)        # from the checkpoint's config
    assert m.revision == "CellViT-test.pth"
    x = torch.randint(0, 256, (3, 64, 64, 3), dtype=torch.uint8)
    out = m.encode(x)
    assert out["cls"].shape == (3, 32) and out["central"].shape == (3, 64)   # neck width, token width
    xn = m.normalize(x)
    with torch.inference_mode():
        # CellViT slices the position embedding: the 4x4 grid uses its top-left [:4, :4], not an interpolation
        ref = m.build_reference()(xn)
        assert torch.allclose(out["cls"], ref, atol=1e-5)
        cls, tok = enc.forward_cellvit(xn)                                 # the source module, by hand
        g = 4
        t = enc.patch_embed(xn) + enc.pos_embed[:, :g, :g, :]
        for b in enc.blocks:
            t = b(t)
        assert torch.allclose(tok, t, atol=1e-5)
        central = t.flatten(1, 2)[:, central_flat(g)].mean(1)                # rows/cols 1, 2 of the 4x4 grid
        assert torch.allclose(out["central"], central, atol=1e-5)
        # at the full grid the slice is the whole embedding: same as SAM's own forward
        full = torch.randn(2, 3, 128, 128)
        assert torch.allclose(enc.forward_cellvit(full)[0], enc(full).flatten(2).mean(-1), atol=1e-5)


def test_cellvit_needs_its_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="weights is not set"):
        E.build_encoder("cellvit", ModelCfg(input_px=256, patch=16), device="cpu")
    with pytest.raises(FileNotFoundError, match="not found"):
        E.build_encoder("cellvit", ModelCfg(input_px=256, patch=16, weights=str(tmp_path / "x.pth")), device="cpu")


def test_repo_and_revision_pinning():
    t = ModelCfg(input_px=448, patch=14, arch="g14")
    assert repo_id("tipsv2", t) == "google/tipsv2-g14"
    assert repo_id("tipsv2", ModelCfg(input_px=448, patch=14)) == "google/tipsv2-l14"
    with pytest.raises(ValueError):
        repo_id("tipsv2", ModelCfg(input_px=448, patch=14, arch="h14"))
    sha = "a" * 40
    # a sha recorded for another size is not applied (fetch-weights again after changing arch)
    assert pin_revision("tipsv2", t, {"tipsv2": {"repo": "google/tipsv2-l14", "sha": sha}}).revision is None
    assert pin_revision("tipsv2", t, {"tipsv2": {"repo": "google/tipsv2-g14", "sha": sha}}).revision == sha
    assert pin_revision("uni2", ModelCfg(input_px=224, patch=14, revision="b" * 40),
                        {"uni2": {"repo": "MahmoodLab/UNI2-h", "sha": sha}}).revision == "b" * 40


def test_fetch_weights_checks_a_local_checkpoint(ckpt, tmp_path, monkeypatch, capsys):
    from bench import cli
    path, _ = ckpt
    for v in ("WSI_RAW_ROOT", "WSI_CONVERTED_ROOT", "XENIUM_PROCESSED_OUTPUT_ROOT"):
        monkeypatch.setenv(v, str(tmp_path))
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path / "out"))
    monkeypatch.setenv("CELLVIT_CACHE", str(tmp_path / "nowhere"))
    assert cli.main(["fetch-weights", "--offline", "--models", "cellvit"]) == 1
    assert "CellViT-SAM-H-x40-AMP.pth" in capsys.readouterr().out
    os.makedirs(tmp_path / "cache")
    os.replace(path, tmp_path / "cache" / "CellViT-SAM-H-x40-AMP.pth")
    monkeypatch.setenv("CELLVIT_CACHE", str(tmp_path / "cache"))
    assert cli.main(["fetch-weights", "--offline", "--models", "cellvit"]) == 0
    rec = json.loads((tmp_path / "out" / "weights_revisions.json").read_text())["cellvit"]
    assert rec["repo"] == "local" and len(rec["sha"]) == 16 and rec["file"].endswith("CellViT-SAM-H-x40-AMP.pth")
    m = ModelCfg(input_px=256, patch=16, weights=rec["file"])
    assert local_weights_problem("cellvit", m) is None and pin_revision("cellvit", m, {"cellvit": rec}).revision == rec["sha"]
    assert "cellvit" in LOCAL


# ── TIPSv2: the wrapper's glue, with a stand-in for the repo's image_encoder.py ──

FAKE_IMAGE_ENCODER = textwrap.dedent('''
    import torch
    from torch import nn

    class Attention(nn.Module):                  # DINOv2 / TIPS attention, as in image_encoder.py
        def __init__(self, dim, num_heads):
            super().__init__()
            self.num_heads = num_heads
            self.scale = (dim // num_heads) ** -0.5
            self.qkv = nn.Linear(dim, dim * 3)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(0.0)

        def forward(self, x):
            b, n, c = x.shape
            qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
            attn = (qkv[0] * self.scale) @ qkv[1].transpose(-2, -1)
            x = (attn.softmax(-1) @ qkv[2]).transpose(1, 2).reshape(b, n, c)
            return self.proj_drop(self.proj(x))

    class VisionTransformer(nn.Module):
        def __init__(self, img_size, patch_size, **kw):
            super().__init__()
            self.kw, self.patch_size, d = kw, patch_size, 16
            self.patch_embed = nn.Conv2d(3, d, patch_size, patch_size)
            self.cls_token = nn.Parameter(torch.randn(1, 1, d))
            self.register_tokens = nn.Parameter(torch.randn(1, 1, d))
            self.attn = Attention(d, 2)
            self.norm = nn.LayerNorm(d)

        def forward_features(self, x):
            t = self.patch_embed(x).flatten(2).transpose(1, 2)
            t = torch.cat([self.cls_token.expand(len(t), -1, -1), self.register_tokens.expand(len(t), -1, -1), t], 1)
            t = self.norm(t + self.attn(t))
            return {"x_norm_1st_clstoken": t[:, :1], "x_norm_2nd_clstoken": t[:, 1:2], "x_norm_patchtokens": t[:, 2:]}

    def vit_base(**kw):
        return VisionTransformer(**kw)
''')


def test_tipsv2_loads_the_vision_tower_only(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    import huggingface_hub
    (tmp_path / "image_encoder.py").write_text(FAKE_IMAGE_ENCODER)
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": {
        "hidden_size": 768, "num_hidden_layers": 12, "image_size": 56, "patch_size": 14,
        "use_swiglu_ffn": False, "layerscale_value": 1.0}}))
    sys.path.insert(0, str(tmp_path))
    try:
        import image_encoder as fake
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("image_encoder", None)
    torch.manual_seed(1)
    src = fake.vit_base(img_size=56, patch_size=14).eval()
    sd = {f"vision_encoder.{k}": v for k, v in src.state_dict().items()}
    sd["text_encoder.emb.weight"] = torch.zeros(4, 2)                     # text tower: not loaded
    save_file(sd, str(tmp_path / "model.safetensors"))
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, f, revision=None, **kw: asked.append((repo, f)) or str(tmp_path / f))
    m = E.build_encoder("tipsv2", ModelCfg(input_px=56, patch=14, arch="b14"), device="cpu", precision="fp32")
    assert {r for r, _ in asked} == {"google/tipsv2-b14"}
    assert m.model.kw["ffn_layer"] == "mlp" and m.model.kw["block_chunks"] == 0           # as TIPSv2Model builds it
    assert m.model.kw["interpolate_antialias"] is True and m.model.kw["interpolate_offset"] == 0.0
    x = torch.randint(0, 256, (2, 56, 56, 3), dtype=torch.uint8)
    out = m.encode(x)
    xn = x.permute(0, 3, 1, 2).float() / 255                                 # [0, 1], no mean/std
    with torch.inference_mode():
        ref = src.forward_features(xn)                                       # plain attention
    assert torch.allclose(out["cls"], ref["x_norm_1st_clstoken"][:, 0], atol=1e-5)   # SDPA == softmax attention
    assert torch.allclose(out["central"], ref["x_norm_patchtokens"][:, central_flat(4)].mean(1), atol=1e-5)
    assert "XFORMERS_DISABLED" not in os.environ
