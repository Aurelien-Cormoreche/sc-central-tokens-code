"""Frozen encoders. Each one runs ONE forward pass per crop and returns both the model-card
standard embedding (`cls` readout) and the final-layer patch-token grid (for `central`).

    enc = build_encoder("uni2", cfg.models["uni2"], input_px=224, device="cuda", precision="bf16")
    out = enc.encode(crops_uint8)   # crops (B, N, N, 3) uint8 on the device
    out["cls"], out["central"]       # float32 (B, D_std), (B, D_tok)

`reference(x)` reproduces the official model-card snippet (fresh model built with the card's
exact kwargs, plain model(x)); `bench smoke` compares it with `features()` for parity.

Standard embeddings (verified against model cards / official code, 2026-11):
  uni2      CLS (1536)                      timm hf-hub:MahmoodLab/UNI2-h, 8 register tokens
  conch15   attentional pooler + LN (768)   TRIDENT create_model_from_pretrained, trunk ViT-L/16
  virchow2  CLS || mean(patch tokens) (2560) timm hf-hub:paige-ai/Virchow2, 4 register tokens
  hoptimus1 CLS (1536)                      timm hf-hub:bioptimus/H-optimus-1, 4 register tokens
  lemon     CLS (384, ViT-S/8)              timm VisionTransformer as in LEMON's model.py (MIT)
  genbio    3 x CLS (4608)                  HF AutoModel genbio-ai/genbio-pathfm, per-channel forward
  tipsv2    CLS (1024 for L/14)             google/tipsv2-{arch}: the repo's image_encoder.py + vision weights,
                                            pixels in [0, 1] (no mean/std), 1 register token; natural images
  cellvit   mean of the SAM neck (256)      CellViT-SAM-H checkpoint (local file): SAM ViT-H/16 with windowed
                                            attention; `central` = last-block tokens (1280), as CellViT++'s cells
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import logging
import os
import sys
import types
import warnings
from functools import partial
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.config import ModelCfg
from bench.models.catalog import REPOS, local_weights_problem, repo_id
from bench.models.readouts import central_flat

LOG = logging.getLogger(__name__)

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _hub(repo: str, revision: Optional[str]) -> str:
    return f"hf-hub:{repo}@{revision}" if revision else f"hf-hub:{repo}"


class Encoder:
    name = "base"
    mean, std = IMAGENET

    def __init__(self, mcfg: ModelCfg, input_px: int, device: str = "cuda", precision: str = "bf16"):
        if input_px % mcfg.patch:
            raise ValueError(f"{self.name}: input {input_px} px is not a multiple of patch {mcfg.patch}")
        self.mcfg = mcfg
        self.input_px = input_px
        self.patch = mcfg.patch
        self.grid = input_px // mcfg.patch
        self.device = torch.device(device)
        self.precision = precision if self.device.type == "cuda" else "fp32"
        self.model: Optional[nn.Module] = None
        self.revision = mcfg.revision
        self._mean = torch.tensor(self.mean, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(self.std, device=self.device).view(1, 3, 1, 1)
        self._central = central_flat(self.grid).to(self.device)

    # ── to implement ──
    def build(self) -> nn.Module:
        raise NotImplementedError

    def features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: normalised (B, 3, N, N) -> (standard embedding (B, D), patch tokens (B, g*g, Dt))."""
        raise NotImplementedError

    def build_reference(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """Official model-card forward (normalised input -> standard embedding)."""
        model = self.model
        return lambda x: model(x)

    # ── shared ──
    def load(self) -> "Encoder":
        self.model = self.build().eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        return self

    def normalize(self, crops_uint8: torch.Tensor) -> torch.Tensor:
        """(B, N, N, 3) uint8 -> (B, 3, N, N) float, contiguous (standard NCHW layout, as the model cards'
        preprocessing gives; after the permute it would stay channels-last in memory, and GenBio's
        forward does pixel_values.view(b * 3, 1, h, w), which fails on that)."""
        x = crops_uint8.permute(0, 3, 1, 2).float().div_(255.0)
        return ((x - self._mean) / self._std).contiguous()

    def autocast(self):
        if self.precision == "fp32":
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=_DTYPES[self.precision])

    @torch.inference_mode()
    def encode(self, crops_uint8: torch.Tensor, central: bool = True,
               pool: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """cls (+ central) per crop; with `pool` ((B, g*g) token weights, rows summing to 1) also "nucleus" =
        the weighted mean of the tokens (bench.models.readouts.nucleus_weights), from the same forward pass."""
        x = self.normalize(crops_uint8)
        with self.autocast():
            std, tokens = self.features(x)
        g = self.grid
        if tokens.shape[1] != g * g:
            raise RuntimeError(f"{self.name}: expected {g * g} patch tokens for {self.input_px} px, got {tokens.shape[1]}")
        out = {"cls": std.float()}
        if central:
            out["central"] = tokens.index_select(1, self._central).float().mean(dim=1)
        if pool is not None:
            out["nucleus"] = torch.bmm(pool.float().unsqueeze(1), tokens.float()).squeeze(1)
        return out

    @torch.inference_mode()
    def tokens(self, crops_uint8: torch.Tensor) -> torch.Tensor:
        """(B, g*g, Dt) float32 patch tokens (multicell readout)."""
        x = self.normalize(crops_uint8)
        with self.autocast():
            _, tokens = self.features(x)
        return tokens.float()

    @property
    def dims(self) -> Dict[str, int]:
        with torch.inference_mode():
            x = torch.zeros(1, self.input_px, self.input_px, 3, dtype=torch.uint8, device=self.device)
            out = self.encode(x)
        d = {k: int(v.shape[1]) for k, v in out.items()}
        d["nucleus"] = d["central"]               # a mean of patch tokens, like central
        return d


# ── timm models ──

class _Timm(Encoder):
    repo = ""

    def card_kwargs(self) -> dict:
        return {}

    def build(self) -> nn.Module:
        import timm
        kw = {**self.card_kwargs(), "dynamic_img_size": True}
        return timm.create_model(_hub(self.repo, self.revision), pretrained=True, **kw)

    def build_reference(self):
        import timm
        ref = timm.create_model(_hub(self.repo, self.revision), pretrained=True, **self.card_kwargs())
        ref = ref.eval().to(self.device)
        return lambda x: ref(x)

    def _tokens(self, x):
        t = self.model.forward_features(x)
        return t, t[:, self.model.num_prefix_tokens:]


class UNI2(_Timm):
    name = "uni2"
    repo = REPOS[name]

    def card_kwargs(self) -> dict:
        import timm
        return {"img_size": 224, "patch_size": 14, "depth": 24, "num_heads": 24, "init_values": 1e-5,
                "embed_dim": 1536, "mlp_ratio": 2.66667 * 2, "num_classes": 0, "no_embed_class": True,
                "mlp_layer": timm.layers.SwiGLUPacked, "act_layer": torch.nn.SiLU, "reg_tokens": 8,
                "dynamic_img_size": True}

    def features(self, x):
        t, tok = self._tokens(x)
        return t[:, 0], tok


class Virchow2(_Timm):
    name = "virchow2"
    repo = REPOS[name]

    def card_kwargs(self) -> dict:
        import timm
        return {"mlp_layer": timm.layers.SwiGLUPacked, "act_layer": torch.nn.SiLU}

    def build_reference(self):
        ref_model = super().build_reference()

        def ref(x):
            out = ref_model(x)                       # (B, 1 + 4 + g*g, 1280)
            return torch.cat([out[:, 0], out[:, 5:].mean(1)], dim=-1)
        return ref

    def features(self, x):
        t, tok = self._tokens(x)
        return torch.cat([t[:, 0], tok.mean(1)], dim=-1), tok


class HOptimus1(_Timm):
    name = "hoptimus1"
    repo = REPOS[name]
    mean, std = (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)

    def card_kwargs(self) -> dict:
        return {"init_values": 1e-5, "dynamic_img_size": False}

    def features(self, x):
        t, tok = self._tokens(x)
        return t[:, 0], tok


# ── CONCH v1.5 (TRIDENT) ──

def trident_conchv15():
    """TRIDENT's model_zoo/conchv1_5/conchv1_5.py, loaded as a standalone file. Importing it through the package
    runs trident/__init__.py, which pulls in TRIDENT's whole WSI stack (bioio, pyvips, opencv, ...); the file
    itself needs only torch, timm and einops, so TRIDENT is installed with --no-deps."""
    import importlib.util
    import sys
    name = "bench_trident_conchv1_5"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.find_spec("trident")          # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("TRIDENT is not installed (scripts/cluster/00_install.sh installs it with --no-deps)")
    path = Path(list(spec.submodule_search_locations)[0]) / "patch_encoder_models/model_zoo/conchv1_5/conchv1_5.py"
    fspec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(fspec)
    sys.modules[name] = mod
    fspec.loader.exec_module(mod)
    return mod


class Conch15(Encoder):
    name = "conch15"
    repo = REPOS[name]

    def build(self) -> nn.Module:
        # = TRIDENT's conchv1_5.create_model_from_pretrained without its torchvision eval transform
        from huggingface_hub import hf_hub_download
        mod = trident_conchv15()
        ckpt = hf_hub_download(self.repo, "pytorch_model_vision.bin", revision=self.revision)
        model = mod.CONCHVisionTower()
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd["trunk.pos_embed"] = mod.resize_pos_embed(model.trunk, sd["trunk.pos_embed"], verbose=False)
        model.load_state_dict(sd, strict=True)
        return model

    def features(self, x):
        t = self.model.trunk.forward_features(x)                   # (B, 1 + g*g, 1024), final norm applied
        pooled = self.model.ln_contrast(self.model.attn_pool_contrast(t)[:, 0])
        return pooled, t[:, 1:]


# ── LEMON ──

class Lemon(Encoder):
    name = "lemon"
    repo = REPOS[name]

    def __init__(self, mcfg: ModelCfg, input_px: int, device: str = "cuda", precision: str = "bf16"):
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(self.repo, "mean_std.json", revision=mcfg.revision)) as fh:
            st = json.load(fh)
        self.mean, self.std = tuple(st["mean"]), tuple(st["std"])
        super().__init__(mcfg, input_px, device, precision)

    def _arch(self, dynamic: bool) -> nn.Module:
        # identical to LEMON's build_lemon_moco_backbone (num_heads=12 for both archs, as there)
        from timm.models.vision_transformer import VisionTransformer
        arch = self.mcfg.arch or "vits8"
        return VisionTransformer(img_size=40, patch_size=8, embed_dim=384 if arch == "vits8" else 768, depth=12,
                                 num_heads=12, mlp_ratio=4, qkv_bias=True,
                                 norm_layer=partial(nn.LayerNorm, eps=1e-6), num_classes=0,
                                 dynamic_img_size=dynamic)

    def _state(self) -> dict:
        from huggingface_hub import hf_hub_download
        arch = self.mcfg.arch or "vits8"
        ckpt = torch.load(hf_hub_download(self.repo, f"lemon_{arch}.pth.tar", revision=self.revision),
                          map_location="cpu", weights_only=True)
        out = {}
        for k, v in ckpt["state_dict"].items():
            k = k.removeprefix("module.")
            if k.startswith("base_encoder.") and not k.startswith(("base_encoder.head.", "base_encoder.fc.")):
                out[k.removeprefix("base_encoder.")] = v
        return out

    def _load(self, dynamic: bool) -> nn.Module:
        m = self._arch(dynamic)
        res = m.load_state_dict(self._state(), strict=False)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f"LEMON weights mismatch: missing {res.missing_keys} unexpected {res.unexpected_keys}")
        return m

    def build(self) -> nn.Module:
        return self._load(dynamic=True)

    def build_reference(self):
        ref = self._load(dynamic=False).eval().to(self.device)
        return lambda x: ref(x)

    def features(self, x):
        t = self.model.forward_features(x)
        return t[:, 0], t[:, self.model.num_prefix_tokens:]


# ── GenBio-PathFM ──

class GenBio(Encoder):
    name = "genbio"
    repo = REPOS[name]
    mean, std = (0.697, 0.575, 0.728), (0.188, 0.240, 0.187)

    def build(self) -> nn.Module:
        from transformers import AutoModel
        return AutoModel.from_pretrained(self.repo, trust_remote_code=True, revision=self.revision)

    def features(self, x):
        cls, patches = self.model.forward_with_patches(x)   # (B, 3*1536), (B, g*g, 3*1536)
        return cls, patches


# ── TIPSv2 (Google DeepMind; natural images) ──

def _file_module(path: str, prefix: str):
    """Import a single .py file under a name unique to its path (no package import, no remote-code machinery)."""
    name = f"{prefix}_{hashlib.md5(str(path).encode()).hexdigest()[:10]}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sdpa(model: nn.Module) -> nn.Module:
    """Swap DINOv2-style softmax attention (q*scale @ k^T, softmax, @ v) for F.scaled_dot_product_attention: the
    same maths with fused kernels (1026 tokens at 448 px). Modules without qkv/proj/num_heads/scale are left alone."""
    def forward(self, x, attn_bias=None):
        if attn_bias is not None:
            raise ValueError("nested-tensor attention bias is not supported")
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=self.scale)
        x = self.proj(x.transpose(1, 2).reshape(b, n, c))
        return self.proj_drop(x) if hasattr(self, "proj_drop") else x
    n = 0
    for m in model.modules():
        if all(hasattr(m, a) for a in ("qkv", "proj", "num_heads", "scale")):
            m.forward = types.MethodType(forward, m)
            n += 1
    if not n:
        raise RuntimeError("no attention module found to switch to scaled_dot_product_attention")
    return model


class TIPSv2(Encoder):
    """The vision tower of google/tipsv2-{arch}, built from the repo's own image_encoder.py with the
    vision_encoder.* weights of model.safetensors -- what TIPSv2Model.encode_image runs, without the text tower
    (sentencepiece) or transformers' remote-code loader (the repo targets transformers 5.x)."""
    name = "tipsv2"
    mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)         # model card: pixels in [0, 1], no normalisation
    GEOMETRY = {(768, 12): "vit_base", (1024, 24): "vit_large", (1152, 27): "vit_so400m", (1536, 40): "vit_giant2"}

    def _file(self, f: str) -> str:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id(self.name, self.mcfg), f, revision=self.revision)

    def build(self) -> nn.Module:
        from safetensors import safe_open
        with open(self._file("config.json")) as fh:
            vc = json.load(fh)["vision_config"]
        # deterministic: the plain-PyTorch SwiGLU / attention whether or not xformers is installed
        old = os.environ.get("XFORMERS_DISABLED")
        os.environ["XFORMERS_DISABLED"] = "1"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = _file_module(self._file("image_encoder.py"), "bench_tipsv2_image_encoder")
        finally:
            if old is None:
                os.environ.pop("XFORMERS_DISABLED", None)
            else:
                os.environ["XFORMERS_DISABLED"] = old
        fn = getattr(mod, self.GEOMETRY[(vc["hidden_size"], vc["num_hidden_layers"])])
        # = TIPSv2Model.__init__ (modeling_tips.py) with TIPSv2Config's fields
        model = fn(img_size=vc.get("image_size", 448), patch_size=vc.get("patch_size", 14),
                   ffn_layer="swiglu" if vc.get("use_swiglu_ffn", False) else "mlp", block_chunks=0,
                   init_values=vc.get("layerscale_value", 1.0), interpolate_antialias=True, interpolate_offset=0.0)
        if model.patch_size != self.patch:
            raise ValueError(f"tipsv2: models.tipsv2.patch is {self.patch}, the checkpoint's is {model.patch_size}")
        sd = {}
        with safe_open(self._file("model.safetensors"), framework="pt") as f:
            for k in f.keys():
                if k.startswith("vision_encoder."):
                    sd[k[len("vision_encoder."):]] = f.get_tensor(k)
        model.load_state_dict(sd, strict=True)
        return _sdpa(model)

    def build_reference(self):
        """Model card: AutoModel(..., trust_remote_code=True).encode_image(x).cls_token (needs sentencepiece and a
        transformers the remote code accepts; extraction itself does not)."""
        from transformers import AutoModel
        ref = AutoModel.from_pretrained(repo_id(self.name, self.mcfg), trust_remote_code=True,
                                        revision=self.revision).eval().to(self.device)
        return lambda x: ref.encode_image(x).cls_token[:, 0]

    def features(self, x):
        out = self.model.forward_features(x)
        return out["x_norm_1st_clstoken"][:, 0], out["x_norm_patchtokens"]


# ── CellViT (SAM-H encoder; local checkpoint) ──

def _torch_load(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:                       # objects other than tensors / plain containers in the checkpoint
        LOG.warning("%s: weights-only load failed (%s); loading it with full unpickling (a checkpoint you trust)",
                    path, str(e).splitlines()[0][:160])
        return torch.load(path, map_location="cpu", weights_only=False)


def _conf_get(conf: dict, dotted: str, default=None):
    """CellViT stores its run config flattened ("transformations.normalize.mean"); accept nested too."""
    if dotted in conf:
        return conf[dotted]
    cur = conf
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


class CellViT(Encoder):
    """CellViT's SAM image encoder from a CellViT checkpoint ({"arch", "config", "model_state_dict"}; the encoder.*
    weights). Forward = CellViT's ViTCellViTDeit: absolute position embedding sliced to the token grid (how CellViT
    trains on 256 px PanNuke tiles and runs on 1024 px ones).
      cls     = mean of the 256-channel neck output over the grid (CellViT's tissue-classification token)
      central = mean of the central 2x2 last-block tokens (1280-d for SAM-H): CellViT++'s cell embedding is the
                mean of the last-block tokens under the cell's bounding box
    Normalisation from the checkpoint's config (transformations.normalize), else CellViT's default 0.5 / 0.5."""
    name = "cellvit"

    def __init__(self, mcfg: ModelCfg, input_px: int, device: str = "cuda", precision: str = "bf16"):
        problem = local_weights_problem(self.name, mcfg)
        if problem:
            raise FileNotFoundError(problem)
        ckpt = _torch_load(mcfg.weights)
        conf = ckpt.get("config") or {}
        self.arch = ckpt.get("arch")
        self.mean = tuple(float(v) for v in _conf_get(conf, "transformations.normalize.mean", (0.5, 0.5, 0.5)))
        self.std = tuple(float(v) for v in _conf_get(conf, "transformations.normalize.std", (0.5, 0.5, 0.5)))
        sd = ckpt.get("model_state_dict", ckpt)
        self._sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        if not self._sd:
            raise RuntimeError(f"{mcfg.weights}: no encoder.* weights (keys: {list(sd)[:5]} ...)")
        del ckpt, sd
        super().__init__(mcfg, input_px, device, precision)
        self.revision = mcfg.revision or os.path.basename(mcfg.weights)

    def build(self) -> nn.Module:
        from bench.models.sam_vit import sam_from_state_dict
        enc = sam_from_state_dict(self._sd)
        enc.load_state_dict(self._sd, strict=True)
        self._sd = None
        patch = enc.patch_embed.proj.kernel_size[0]
        if patch != self.patch:
            raise ValueError(f"cellvit: models.cellvit.patch is {self.patch}, the checkpoint's is {patch}")
        if self.input_px > enc.img_size:
            raise ValueError(f"cellvit: input {self.input_px} px exceeds the position grid ({enc.img_size} px)")
        return enc

    def build_reference(self):
        """The official encoder when the `cellvit` package is importable (the cluster env is a clone of the cellViT
        env; loaded as src/python/extract_embeddings/inference_providers/cellvit_inference_provider.py does):
        CellViTSAM(...).encoder(x)[0], its classification token. Otherwise SAM's own ImageEncoderViT.forward on a
        copy whose position embedding is CellViT's slice (same token, without the package)."""
        try:
            from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
            from cellvit.utils.tools import unflatten_dict
            ckpt = _torch_load(self.mcfg.weights)
            conf = unflatten_dict(ckpt["config"], ".")
            off = CellViTSAM(model_path=None, num_nuclei_classes=conf["data"]["num_nuclei_classes"],
                             num_tissue_classes=conf["data"]["num_tissue_classes"],
                             vit_structure=conf["model"]["backbone"],
                             regression_loss=conf["model"].get("regression_loss", False))
            off.load_state_dict(ckpt["model_state_dict"])
            off = off.eval().to(self.device)
            LOG.info("cellvit reference: the cellvit package's CellViTSAM encoder")
            return lambda x: off.encoder(x)[0]
        except Exception as e:                             # no cellvit package, or another version of it
            LOG.info("cellvit reference: SAM forward with the sliced position embedding (cellvit package: %s)",
                     str(e).splitlines()[0][:120] if str(e) else type(e).__name__)
        import copy
        ref = copy.deepcopy(self.model)
        g = self.grid
        ref.pos_embed = nn.Parameter(ref.pos_embed[:, :g, :g, :].clone(), requires_grad=False)
        return lambda x: ref(x).flatten(2).mean(-1)

    def features(self, x):
        cls, tok = self.model.forward_cellvit(x)               # (B, 256), (B, g, g, 1280)
        return cls, tok.flatten(1, 2)                          # row-major: token (r, c) at r * g + c


# ── tiny random ViT (CPU tests / synthetic smoke only) ──

class Tiny(Encoder):
    name = "tiny"

    def build(self) -> nn.Module:
        from timm.models.vision_transformer import VisionTransformer
        torch.manual_seed(0)
        return VisionTransformer(img_size=self.mcfg.input_px, patch_size=self.patch, embed_dim=32, depth=2,
                                 num_heads=2, num_classes=0, reg_tokens=2, dynamic_img_size=True)

    def build_reference(self):
        model = self.model
        return lambda x: model(x)

    def features(self, x):
        t = self.model.forward_features(x)
        return t[:, 0], t[:, self.model.num_prefix_tokens:]


ENCODERS = {c.name: c for c in (UNI2, Conch15, Virchow2, HOptimus1, Lemon, GenBio, TIPSv2, CellViT, Tiny)}


def build_encoder(name: str, mcfg: ModelCfg, input_px: Optional[int] = None, device: str = "cuda",
                  precision: str = "bf16") -> Encoder:
    if name not in ENCODERS:
        raise KeyError(f"no encoder named {name!r} (known: {', '.join(ENCODERS)})")
    return ENCODERS[name](mcfg, input_px or mcfg.input_px, device, precision).load()

