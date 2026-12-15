"""latent_di tokenizer, inference only: images <-> FSQ code indices on the latent of the taesd
autoencoder the checkpoint carries (tae.*, taef2 = the FLUX.2 latent). Same modules and key layout as
ai-toolkit's extensions/ostris_mgit/src/latent_di.py. Every structural value is read from tensor shapes.

  image (B, 3, H, W) in [-1, 1] -> tae.encoder -> latent -> fold patch x patch -> TokenEncoder -> FSQ
      -> indices (B, h, w, groups)
  indices -> level embedding -> TokenDecoder -> unfold -> latent -> tae.decoder -> image
"""

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher

HEAD_DIM = 64
ROPE_THETA = 10000.0
NORM_EPS = 1e-6
TAE_DOWN = 8
FSQ_EPS = 1e-3


@dataclass
class LatentDIConfig:
    latent_channels: int
    patch: int
    levels: Tuple[int, ...]  # of ONE code
    groups: int  # codes per position
    enc_width: int
    enc_depth: int
    dec_width: int
    dec_depth: int
    mlp_ratio: int
    attn_window: int

    @property
    def token_dim(self) -> int:
        return self.latent_channels * self.patch**2

    @property
    def spatial_compression(self) -> int:
        return TAE_DOWN * self.patch

    @property
    def codebook_size(self) -> int:
        return math.prod(self.levels)


def _depth(state: Dict[str, torch.Tensor], prefix: str) -> int:
    return len({k[len(prefix) :].split(".")[0] for k in state if k.startswith(prefix)})


def config_from_state(state: Dict[str, torch.Tensor]) -> LatentDIConfig:
    if "tae.decoder.1.weight" not in state:
        raise ValueError("not a latent_di checkpoint with its taesd autoencoder (no tae.* keys)")
    enc_width, token_dim = state["encoder.proj_in.weight"].shape
    dec_width = state["decoder.proj_out.weight"].shape[1]
    latent_channels = state["tae.decoder.1.weight"].shape[1]
    all_levels = [int(v) for v in state["quantizer._levels"].tolist()]
    groups = int((state["quantizer._basis"] == 1).sum())  # the basis restarts at 1 on every group
    return LatentDIConfig(
        latent_channels=latent_channels,
        patch=math.isqrt(token_dim // latent_channels),
        levels=tuple(all_levels[: len(all_levels) // groups]),
        groups=groups,
        enc_width=enc_width,
        enc_depth=_depth(state, "encoder.blocks."),
        dec_width=dec_width,
        dec_depth=_depth(state, "decoder.blocks."),
        mlp_ratio=state["decoder.blocks.0.fc1.weight"].shape[0] // dec_width,
        attn_window=int(state["attn_window"]) if "attn_window" in state else 0,
    )


# ----------------------------------------------------------------------
# taesd autoencoder (madebyollin/taesd layout)
# ----------------------------------------------------------------------
def _conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class _Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class _TAEBlock(nn.Module):
    def __init__(self, n_in, n_out, use_midblock_gn=False):
        super().__init__()
        self.conv = nn.Sequential(_conv(n_in, n_out), nn.ReLU(), _conv(n_out, n_out), nn.ReLU(), _conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.fuse = nn.ReLU()
        self.pool = None
        if use_midblock_gn:
            n_gn = n_in * 4
            self.pool = nn.Sequential(
                nn.Conv2d(n_in, n_gn, 1, bias=False), nn.GroupNorm(4, n_gn), nn.ReLU(inplace=True), nn.Conv2d(n_gn, n_in, 1, bias=False)
            )

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return self.fuse(self.conv(x) + self.skip(x))


def _tae_encoder(latent_channels, gn):
    B = _TAEBlock
    return nn.Sequential(
        _conv(3, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64), B(64, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64), B(64, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64, gn), B(64, 64, gn), B(64, 64, gn),
        _conv(64, latent_channels),
    )


def _tae_decoder(latent_channels, gn):
    B = _TAEBlock
    return nn.Sequential(
        _Clamp(), _conv(latent_channels, 64), nn.ReLU(),
        B(64, 64, gn), B(64, 64, gn), B(64, 64, gn), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), B(64, 64), B(64, 64), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), B(64, 64), B(64, 64), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), _conv(64, 3),
    )


class TAE(nn.Module):
    """Images in [-1, 1] here; taesd's own convention is [0, 1]."""

    def __init__(self, latent_channels: int, use_midblock_gn: bool):
        super().__init__()
        self.encoder = _tae_encoder(latent_channels, use_midblock_gn)
        self.decoder = _tae_decoder(latent_channels, use_midblock_gn)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(((images + 1) / 2).contiguous(memory_format=torch.channels_last))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return (self.decoder(latents.contiguous(memory_format=torch.channels_last)) * 2 - 1).clamp(-1, 1)


# ----------------------------------------------------------------------
# token transformer
# ----------------------------------------------------------------------
def rope_2d(h: int, w: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    quarter = HEAD_DIM // 4
    freqs = 1.0 / (ROPE_THETA ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    ys = torch.arange(h, device=device, dtype=torch.float32).repeat_interleave(w)
    xs = torch.arange(w, device=device, dtype=torch.float32).repeat(h)
    angles = torch.cat([ys[:, None] * freqs, xs[:, None] * freqs], dim=-1)
    return angles.cos(), angles.sin()


def _rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = t[..., 0::2], t[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2).to(t.dtype)


def _window_plan(h: int, w: int, win_h: int, win_w: int, off_h: int, off_w: int, device):
    """-> (index (windows, slots): the token in each window slot, inverse (h * w,): each token's place
    in the flattened windows, mask (windows, slots): True on real tokens)."""
    ys = torch.arange(h, device=device) + off_h
    xs = torch.arange(w, device=device) + off_w
    rows, cols = -(-(h + off_h) // win_h), -(-(w + off_w) // win_w)
    slots = win_h * win_w
    inverse = (((ys // win_h)[:, None] * cols + (xs // win_w)[None, :]) * slots + (ys % win_h)[:, None] * win_w + (xs % win_w)[None, :]).flatten().clone()
    index = torch.zeros(rows * cols, slots, dtype=torch.long, device=device)
    index.view(-1)[inverse] = torch.arange(h * w, device=device)
    mask = torch.zeros(rows * cols, slots, dtype=torch.bool, device=device)
    mask.view(-1)[inverse] = True
    return index, inverse, mask


def window_plans(h: int, w: int, window: int, device):
    """(plain windows, windows moved by half a window), used by alternate blocks. None = global."""
    if window <= 0:
        return None
    win_h, win_w = min(window, h), min(window, w)
    plain = _window_plan(h, w, win_h, win_w, 0, 0, device)
    off_h = win_h // 2 if h > win_h else 0
    off_w = win_w // 2 if w > win_w else 0
    return plain, (_window_plan(h, w, win_h, win_w, off_h, off_w, device) if off_h or off_w else plain)


class Block(nn.Module):
    def __init__(self, width: int, mlp_ratio: int):
        super().__init__()
        self.heads = width // HEAD_DIM
        self.norm1 = nn.RMSNorm(width, eps=NORM_EPS)
        self.qkv = nn.Linear(width, width * 3)
        self.q_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.k_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.RMSNorm(width, eps=NORM_EPS)
        self.fc1 = nn.Linear(width, width * mlp_ratio)
        self.fc2 = nn.Linear(width * mlp_ratio, width)

    def forward(self, x, cos, sin, index=None, inverse=None, mask=None):
        b, n, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        q = _rotate(self.q_norm(q), cos, sin)
        k = _rotate(self.k_norm(k), cos, sin)
        if index is None:
            attn = F.scaled_dot_product_attention(q, k, v)
        else:
            windows, slots = index.shape
            q, k, v = (t[:, :, index].transpose(1, 2).reshape(b * windows, self.heads, slots, HEAD_DIM) for t in (q, k, v))
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.repeat(b, 1)[:, None, None, :])
            attn = attn.view(b, windows, self.heads, slots, HEAD_DIM).transpose(1, 2).flatten(2, 3)[:, :, inverse]
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, width))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


def _run_blocks(blocks, x, cos, sin, plans):
    for i, block in enumerate(blocks):
        index, inverse, mask = plans[i % 2] if plans is not None else (None, None, None)
        x = block(x, cos, sin, index, inverse, mask)
    return x


class TokenEncoder(nn.Module):
    def __init__(self, cfg: LatentDIConfig):
        super().__init__()
        self.proj_in = nn.Linear(cfg.token_dim, cfg.enc_width)
        self.blocks = nn.ModuleList([Block(cfg.enc_width, cfg.mlp_ratio) for _ in range(cfg.enc_depth)])
        self.norm_out = nn.RMSNorm(cfg.enc_width, eps=NORM_EPS)
        self.proj_out = nn.Linear(cfg.enc_width, len(cfg.levels) * cfg.groups)

    def forward(self, tokens, cos, sin, plans=None):
        return self.proj_out(self.norm_out(_run_blocks(self.blocks, self.proj_in(tokens), cos, sin, plans)))


class TokenDecoder(nn.Module):
    def __init__(self, cfg: LatentDIConfig):
        super().__init__()
        self.level_embed = nn.Embedding(sum(cfg.levels) * cfg.groups, cfg.dec_width)
        self.blocks = nn.ModuleList([Block(cfg.dec_width, cfg.mlp_ratio) for _ in range(cfg.dec_depth)])
        self.norm_out = nn.RMSNorm(cfg.dec_width, eps=NORM_EPS)
        self.proj_out = nn.Linear(cfg.dec_width, cfg.token_dim)

    def forward(self, digits, levels, cos, sin, plans=None):
        """digits (B, N, D) level indices -> (B, N, token_dim)."""
        offset = torch.cumsum(levels, 0) - levels
        x = self.level_embed(digits + offset).sum(-2)
        return self.proj_out(self.norm_out(_run_blocks(self.blocks, x, cos, sin, plans)))


class FSQuantizer(nn.Module):
    """Each of the D dims is bounded by tanh and rounded to one of levels[d] values; the code index is
    the mixed-radix number of the digits (first dim least significant). groups > 1: the levels repeat
    that many times and every repeat is a code with its own index."""

    def __init__(self, levels, groups: int = 1):
        super().__init__()
        self.groups = int(groups)
        lv = torch.tensor(list(levels), dtype=torch.int32)
        basis = torch.cumprod(torch.cat([torch.ones(1, dtype=torch.int32), lv[:-1]]), 0).to(torch.int32)
        self.register_buffer("_levels", lv.repeat(self.groups))
        self.register_buffer("_basis", basis.repeat(self.groups))

    def digits(self, z: torch.Tensor) -> torch.Tensor:
        """z (..., D) unquantized -> level indices (..., D)."""
        levels = self._levels.float()
        half_l = (levels - 1) * (1 + FSQ_EPS) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        bounded = torch.tanh(z.float() + torch.atanh(offset / half_l)) * half_l - offset
        return (bounded.round() + (self._levels // 2).float()).round().long()

    def to_indices(self, digits: torch.Tensor) -> torch.Tensor:
        """digits (..., D) -> indices (...,), or (..., groups) with groups > 1."""
        indices = (digits * self._basis.long()).unflatten(-1, (self.groups, -1)).sum(-1)
        return indices[..., 0] if self.groups == 1 else indices

    def to_digits(self, indices: torch.Tensor) -> torch.Tensor:
        """indices (...,), or (..., groups) with groups > 1 -> digits (..., D)."""
        indices = indices.long()
        if self.groups == 1:
            indices = indices.unsqueeze(-1)
        else:
            indices = indices.repeat_interleave(self._levels.numel() // self.groups, dim=-1)
        return torch.div(indices, self._basis.long(), rounding_mode="floor") % self._levels.long()


class LatentDI(nn.Module):
    def __init__(self, cfg: LatentDIConfig, tae_midblock_gn: bool = False):
        super().__init__()
        self.cfg = cfg
        self.tae = TAE(cfg.latent_channels, tae_midblock_gn)
        self.encoder = TokenEncoder(cfg)
        self.quantizer = FSQuantizer(cfg.levels, cfg.groups)
        self.decoder = TokenDecoder(cfg)
        self.register_buffer("attn_window", torch.tensor(int(cfg.attn_window), dtype=torch.long))

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [-1, 1] -> code indices (B, H/s, W/s, groups)."""
        latent = self.tae.encode(images)
        p = self.cfg.patch
        h, w = latent.shape[2] // p, latent.shape[3] // p
        tokens = F.pixel_unshuffle(latent, p).flatten(2).transpose(1, 2)
        cos, sin = rope_2d(h, w, latent.device)
        z = self.encoder(tokens, cos, sin, window_plans(h, w, self.cfg.attn_window, latent.device))
        indices = self.quantizer.to_indices(self.quantizer.digits(z)).unflatten(1, (h, w))
        return indices if self.cfg.groups > 1 else indices.unsqueeze(-1)

    @torch.no_grad()
    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        """code indices (B, h, w, groups) -> images (B, 3, H, W) in [-1, 1]."""
        if self.cfg.groups == 1:
            indices = indices[..., 0]
        b, h, w = indices.shape[:3]
        cos, sin = rope_2d(h, w, indices.device)
        plans = window_plans(h, w, self.cfg.attn_window, indices.device)
        tokens = self.decoder(self.quantizer.to_digits(indices.flatten(1, 2)), self.quantizer._levels.long(), cos, sin, plans)
        latent = F.pixel_shuffle(tokens.transpose(1, 2).reshape(b, -1, h, w), self.cfg.patch)
        return self.tae.decode(latent)


class MGITVAE:
    """The tokenizer as comfy sees it: fp32 weights behind a ModelPatcher, loaded to the GPU on use.
    Rides comfy's VAE type: decode / encode are what the core VAE Decode / VAE Encode nodes call."""

    def __init__(self, state: Dict[str, torch.Tensor]):
        """state: the tokenizer's own keys (a checkpoint's tokenizer_di.* tensors, prefix removed)."""
        state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
        cfg = config_from_state(state)
        state.setdefault("attn_window", torch.zeros((), dtype=torch.long))
        midblock_gn = any(k.startswith("tae.") and ".pool." in k for k in state)
        with torch.device("meta"):
            model = LatentDI(cfg, midblock_gn)
        model.load_state_dict(state, assign=True, strict=True)
        model.tae.to(memory_format=torch.channels_last)
        self.model = model.eval().requires_grad_(False)
        self.cfg = cfg
        self.patcher = comfy.model_patcher.ModelPatcher(
            self.model,
            load_device=comfy.model_management.vae_device(),
            offload_device=comfy.model_management.vae_offload_device(),
        )

    @property
    def compression(self) -> int:
        return self.cfg.spatial_compression

    @property
    def groups(self) -> int:
        return self.cfg.groups

    @property
    def device(self) -> torch.device:
        return self.patcher.load_device

    def load(self):
        comfy.model_management.load_models_gpu([self.patcher])

    def decode_one(self, indices: torch.Tensor) -> torch.Tensor:
        """(1, h, w, groups) on any device, model already loaded -> (1, 3, H, W) in [-1, 1] on the load device."""
        return self.model.decode(indices.to(self.device, torch.long))

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """LATENT samples (B, groups, h, w) -> IMAGE (B, H, W, 3) in [0, 1] on the cpu."""
        self.load()
        grid = codes.permute(0, 2, 3, 1)
        out = []
        for index in range(grid.shape[0]):
            comfy.model_management.throw_exception_if_processing_interrupted()
            image = self.decode_one(grid[index : index + 1])
            out.append(((image.float() + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1).cpu())
        return torch.cat(out)

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """IMAGE (B, H, W, 3) in [0, 1] -> LATENT samples (B, groups, h, w); center cropped to a multiple of the compression."""
        c = self.compression
        h, w = pixels.shape[1] // c * c, pixels.shape[2] // c * c
        top, left = (pixels.shape[1] - h) // 2, (pixels.shape[2] - w) // 2
        pixels = pixels[:, top : top + h, left : left + w]
        self.load()
        out = []
        for index in range(pixels.shape[0]):
            comfy.model_management.throw_exception_if_processing_interrupted()
            x = pixels[index : index + 1, :, :, :3].permute(0, 3, 1, 2).to(self.device, torch.float32) * 2 - 1
            out.append(self.model.encode(x).permute(0, 3, 1, 2).cpu())
        return torch.cat(out)
