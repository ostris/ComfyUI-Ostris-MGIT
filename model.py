"""Ostris MGIT (https://huggingface.co/ostris/ostris_mgit_preview; ai-toolkit's ostris_mgit arch) on comfy ops: 36 Qwen3 blocks writing latent_di codes.

The checkpoint is an all in one file:

  model.language_model.*   the Qwen3 blocks, final norm and token table
  model.code_in / code_proj / code_head, model.code_levels / code_groups
                           ai-toolkit's code layers
  model.visual.*           the stack's Qwen3-VL vision tower (comfy's Qwen35VisionModel). Loaded, not
                           run by the sampler yet
  tokenizer_di.*           the latent_di tokenizer: codes <-> images (latent_di.py)

model.final_layer2 / model.repa_head (training losses), the base stack's patch embed and timestep embed
are not loaded. Same modules and math as ai-toolkit's extensions/ostris_mgit/src/transformer.py, on
comfy's operations so casting, offloading and patches apply; the module tree keeps the checkpoint's key
names (language_model.layers.N...).

Sequence: [chat(prompt) <|boi_token|>] [image tokens]. The text is causal over itself and never
sees the image, so it runs once per prompt (encode_text -> every block's text keys / values) and
each sampling step runs the image tokens over those (forward_image). Text tokens count up on all
three rope axes, image tokens sit at (4096, 4096 + row, 4096 + col).

Precision is ai-toolkit's: linears and attention in the inference dtype, the residual stream, the
norms and the rope rotation in fp32.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

import comfy.latent_formats
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.storage
import comfy.supported_models_base
import comfy.text_encoders.hidream_o1
import comfy.utils
import folder_paths
from comfy.text_encoders.qwen35 import Qwen35VisionModel

from .latent_di import MGITVAE

ROPE_THETA = 5000000.0
MROPE_SECTION = (24, 20, 20)
NORM_EPS = 1e-6
IMAGE_POS = 4096  # rope offset of the image grid on all three axes
TMS_TOKEN_ID = comfy.text_encoders.hidream_o1.TMS_TOKEN_ID
MODEL_PREFIX = "model."
TOKENIZER_PREFIX = "tokenizer_di."
VISION_PREFIX = "visual."
VISION_HEADS = 16  # every Qwen3-VL size; no tensor shape gives it
# model.* keys this model has no module for: training heads, the base stack's pixel ends, Qwen3-VL's unused deepstack mergers
SKIPPED_PREFIXES = ("lm_head.", "x_embedder.", "t_embedder1.", "final_layer2.", "repa_head.", "visual.deepstack_merger_list.")


def mrope(pos: torch.Tensor, head_dim: int):
    """pos (3, B, N): (t, h, w) per token -> fp32 cos, sin (B, 1, N, head_dim), Qwen3-VL's
    interleaved 3 axis rope."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, head_dim, 2, device=pos.device, dtype=torch.float32) / head_dim))
    freqs = pos.float().unsqueeze(-1) * inv_freq  # (3, B, N, head_dim / 2)
    mixed = freqs[0].clone()
    for axis in (1, 2):
        index = slice(axis, MROPE_SECTION[axis] * 3, 3)
        mixed[..., index] = freqs[axis][..., index]
    angles = torch.cat((mixed, mixed), -1).unsqueeze(1)
    return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin


def rms_norm(x: torch.Tensor, norm, out_dtype: torch.dtype) -> torch.Tensor:
    """rmsnorm and its gain in fp32, then the cast (ai-toolkit's RMSNorm)."""
    x = x.float()
    weight, _, stream = comfy.ops.cast_bias_weight(norm, x, offloadable=True)
    out = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + NORM_EPS) * weight).to(out_dtype)
    comfy.ops.uncast_bias_weight(norm, weight, None, stream)
    return out


def cells_to_tokens(x: torch.Tensor, side: int) -> torch.Tensor:
    """(B, h, w, F) per code position -> (B, h/side * w/side, side^2 * F): the positions of each token, row major."""
    b, h, w, f = x.shape
    x = x.view(b, h // side, side, w // side, side, f).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, (h // side) * (w // side), side * side * f)


def tokens_to_cells(x: torch.Tensor, height: int, width: int, side: int) -> torch.Tensor:
    """(B, height * width, side^2 * F) per token -> (B, height * side * width * side, F) per position, raster order."""
    b = x.shape[0]
    x = x.view(b, height, width, side, side, -1).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, height * side * width * side, -1)


class Attention(nn.Module):
    def __init__(self, dim, heads, kv_heads, head_dim, dtype=None, device=None, operations=None):
        super().__init__()
        self.head_dim = head_dim
        self.kv_groups = heads // kv_heads
        self.q_proj = operations.Linear(dim, heads * head_dim, bias=False, dtype=dtype, device=device)
        self.k_proj = operations.Linear(dim, kv_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.v_proj = operations.Linear(dim, kv_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.o_proj = operations.Linear(heads * head_dim, dim, bias=False, dtype=dtype, device=device)
        self.q_norm = operations.RMSNorm(head_dim, eps=NORM_EPS, elementwise_affine=True, dtype=dtype, device=device)
        self.k_norm = operations.RMSNorm(head_dim, eps=NORM_EPS, elementwise_affine=True, dtype=dtype, device=device)


class MLP(nn.Module):
    def __init__(self, dim, hidden, dtype=None, device=None, operations=None):
        super().__init__()
        self.gate_proj = operations.Linear(dim, hidden, bias=False, dtype=dtype, device=device)
        self.up_proj = operations.Linear(dim, hidden, bias=False, dtype=dtype, device=device)
        self.down_proj = operations.Linear(hidden, dim, bias=False, dtype=dtype, device=device)


class Block(nn.Module):
    def __init__(self, dim, heads, kv_heads, head_dim, hidden, dtype=None, device=None, operations=None):
        super().__init__()
        self.self_attn = Attention(dim, heads, kv_heads, head_dim, dtype=dtype, device=device, operations=operations)
        self.mlp = MLP(dim, hidden, dtype=dtype, device=device, operations=operations)
        self.input_layernorm = operations.RMSNorm(dim, eps=NORM_EPS, elementwise_affine=True, dtype=dtype, device=device)
        self.post_attention_layernorm = operations.RMSNorm(dim, eps=NORM_EPS, elementwise_affine=True, dtype=dtype, device=device)

    def forward(self, x, cos, sin, dtype, ctx_k=None, ctx_v=None, causal=False):
        """x (B, N, dim) fp32 stream; cos / sin (B, 1, N, head_dim) fp32; ctx_k / ctx_v (B, kv_heads, T,
        head_dim) keys / values put before the tokens' own, or None; causal: each token sees itself and
        the ones before it -> (x, this block's own keys, values (B, kv_heads, N, head_dim) in dtype)."""
        attn, mlp = self.self_attn, self.mlp
        y = rms_norm(x, self.input_layernorm, dtype)
        shape = (y.shape[0], y.shape[1], -1, attn.head_dim)
        q = _rotate(rms_norm(attn.q_proj(y).view(shape), attn.q_norm, torch.float32).transpose(1, 2), cos, sin).to(dtype)
        k = _rotate(rms_norm(attn.k_proj(y).view(shape), attn.k_norm, torch.float32).transpose(1, 2), cos, sin).to(dtype)
        v = attn.v_proj(y).view(shape).transpose(1, 2)
        keys, values = (k, v) if ctx_k is None else (torch.cat((ctx_k, k), 2), torch.cat((ctx_v, v), 2))
        keys = keys.repeat_interleave(attn.kv_groups, 1)
        values = values.repeat_interleave(attn.kv_groups, 1)
        out = comfy.ops.scaled_dot_product_attention(q, keys, values, is_causal=causal)
        del q, keys, values
        x = x + attn.o_proj(out.transpose(1, 2).flatten(2)).float()
        y = rms_norm(x, self.post_attention_layernorm, dtype)
        x = x + mlp.down_proj(F.silu(mlp.gate_proj(y)) * mlp.up_proj(y)).float()
        return x, k, v


class LanguageModel(nn.Module):
    def __init__(self, vocab_size, dim, depth, heads, kv_heads, head_dim, hidden, dtype=None, device=None, operations=None):
        super().__init__()
        self.embed_tokens = operations.Embedding(vocab_size, dim, dtype=dtype, device=device)
        self.layers = nn.ModuleList(
            [Block(dim, heads, kv_heads, head_dim, hidden, dtype=dtype, device=device, operations=operations) for _ in range(depth)]
        )
        self.norm = operations.RMSNorm(dim, eps=NORM_EPS, elementwise_affine=True, dtype=dtype, device=device)


class OstrisMGIT(nn.Module):
    def __init__(self, vocab_size=151936, dim=4096, depth=36, heads=32, kv_heads=8, head_dim=128, hidden=12288, code_levels=(8, 8, 8, 5, 5, 5),
                 code_groups=8, code_cells=32, code_head_dim=1024, vision=None, dtype=None, device=None, operations=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        self.head_dim = head_dim
        self.language_model = LanguageModel(vocab_size, dim, depth, heads, kv_heads, head_dim, hidden, dtype=dtype, device=device, operations=operations)
        self.code_levels = tuple(int(v) for v in code_levels)
        self.code_groups = int(code_groups)
        self.code_cells = int(code_cells)
        self.code_in = operations.Linear(self.code_cells * (sum(self.code_levels) + 1), dim, dtype=dtype, device=device)
        self.code_proj = operations.Linear(dim, self.code_cells * code_head_dim, dtype=dtype, device=device)
        self.code_head = operations.Linear(code_head_dim, math.prod(self.code_levels), bias=False, dtype=dtype, device=device)
        # vision: Qwen35VisionModel's config, or None for a checkpoint without the tower
        self.visual = Qwen35VisionModel(dict(vision), device=device, dtype=dtype, ops=operations) if vision else None

    @property
    def codebook_size(self) -> int:
        return math.prod(self.code_levels)

    @property
    def code_side(self) -> int:
        """code grid positions per image token side"""
        return math.isqrt(self.code_cells // self.code_groups)

    @property
    def num_layers(self) -> int:
        return len(self.language_model.layers)

    def cell_features(self, indices: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        """indices (...) code ids, known (...) bool -> (..., levels + 1) fp32: one 1 per digit of a
        known cell, or the last feature alone on a masked one."""
        levels = torch.tensor(self.code_levels, dtype=torch.long, device=indices.device)
        basis = torch.cumprod(torch.cat((levels.new_ones(1), levels[:-1])), 0)
        digits = torch.div(indices.unsqueeze(-1), basis, rounding_mode="floor") % levels
        offset = torch.cumsum(levels, 0) - levels
        hot = torch.zeros(*indices.shape, int(levels.sum()) + 1, device=indices.device)
        hot.scatter_(-1, digits + offset, 1.0)
        hot = hot * known.unsqueeze(-1)
        hot[..., -1] = (~known).float()
        return hot

    def encode_text(self, input_ids: torch.Tensor, dtype: torch.dtype) -> list:
        """input_ids (B, T), no padding -> per block (keys, values), each (B, kv_heads, T, head_dim):
        all the image pass needs of the text."""
        lm = self.language_model
        batch, length = input_ids.shape
        x = lm.embed_tokens(input_ids).float()
        pos = torch.arange(length, device=input_ids.device).view(1, 1, -1).expand(3, batch, -1)
        cos, sin = mrope(pos, self.head_dim)
        out = []
        for layer in lm.layers:
            x, k, v = layer(x, cos, sin, dtype, causal=True)
            out.append((k, v))
        return out

    def forward_image(self, indices, known, text, dtype):
        """indices / known (B, h, w, groups) on the code grid: code ids and which are decided; text:
        encode_text's result -> (B, h * w * groups, head_dim) per cell, in the order of
        indices.flatten(1)."""
        lm = self.language_model
        side = self.code_side
        batch, h, w = indices.shape[:3]
        height, width = h // side, w // side
        device = indices.device

        features = self.cell_features(indices, known).flatten(-2)  # a position's groups side by side
        x = self.code_in(cells_to_tokens(features, side).to(dtype)).float()
        rows = torch.arange(height, device=device).repeat_interleave(width)
        cols = torch.arange(width, device=device).repeat(height)
        pos = (torch.stack((torch.zeros_like(rows), rows, cols)) + IMAGE_POS).unsqueeze(1).expand(3, batch, -1)
        cos, sin = mrope(pos, self.head_dim)
        for index, layer in enumerate(lm.layers):
            x, _, _ = layer(x, cos, sin, dtype, text[index][0], text[index][1])
        x = rms_norm(x, lm.norm, dtype)
        cells = tokens_to_cells(self.code_proj(x), height, width, side)
        return cells.reshape(batch, h * w * self.code_groups, -1)


class MGITCodes(comfy.latent_formats.LatentFormat):
    latent_channels = 8  # codes per 16 px position of the di16 tokenizer
    latent_dimensions = 2


class OstrisMGITConfig(comfy.supported_models_base.BASE):
    unet_config = {}
    unet_extra_config = {}
    sampling_settings = {"multiplier": 1.0, "shift": 1.0}
    # comfy's own model on this stack is 0.033 per pixel on 32 px tokens (34 per token); the fp32 stream on top
    memory_usage_factor = 45.0
    latent_format = MGITCodes
    # no fp16: the stack's down_proj activations overflow it
    supported_inference_dtypes = [torch.bfloat16, torch.float32]

    def model_type(self, state_dict, prefix=""):
        return comfy.model_base.ModelType.FLOW

    def get_model(self, state_dict, prefix="", device=None):
        return OstrisMGITModel(self, device=device)


class OstrisMGITModel(comfy.model_base.BaseModel):
    def __init__(self, model_config, device=None):
        super().__init__(model_config, comfy.model_base.ModelType.FLOW, device=device, unet_model=OstrisMGIT)


def vision_config_from_state_dict(sd):
    """Qwen35VisionModel's config from the tower's tensor shapes; None without a tower. sd: the
    model's own keys."""
    v = VISION_PREFIX
    if v + "pos_embed.weight" not in sd:
        return None
    positions, hidden = sd[v + "pos_embed.weight"].shape
    patch = sd[v + "patch_embed.proj.weight"].shape  # (hidden, channels, frames, patch, patch)
    merge_dim = sd[v + "merger.linear_fc1.weight"].shape[1]
    return {
        "hidden_size": hidden,
        "num_heads": VISION_HEADS,
        "intermediate_size": sd[v + "blocks.0.mlp.linear_fc1.weight"].shape[0],
        "depth": 1 + max(int(k.split(".")[2]) for k in sd if k.startswith(v + "blocks.")),
        "patch_size": patch[-1],
        "temporal_patch_size": patch[2],
        "in_channels": patch[1],
        "spatial_merge_size": math.isqrt(merge_dim // hidden),
        "num_position_embeddings": positions,
        "deepstack_visual_indexes": (),
        "out_hidden_size": sd[v + "merger.linear_fc2.weight"].shape[0],
    }


def unet_config_from_state_dict(sd) -> dict:
    """sd: the model's own keys (no model. prefix). Every structural value from tensor shapes."""
    lm = "language_model."
    vocab_size, dim = sd[lm + "embed_tokens.weight"].shape
    head_dim = sd[lm + "layers.0.self_attn.q_norm.weight"].shape[0]
    levels = tuple(int(v) for v in sd["code_levels"].tolist())
    return {
        "vocab_size": vocab_size,
        "dim": dim,
        "depth": 1 + max(int(k.split(".")[2]) for k in sd if k.startswith(lm + "layers.")),
        "heads": sd[lm + "layers.0.self_attn.q_proj.weight"].shape[0] // head_dim,
        "kv_heads": sd[lm + "layers.0.self_attn.k_proj.weight"].shape[0] // head_dim,
        "head_dim": head_dim,
        "hidden": sd[lm + "layers.0.mlp.gate_proj.weight"].shape[0],
        "code_levels": levels,
        "code_groups": int(sd["code_groups"]) if "code_groups" in sd else 1,
        "code_cells": sd["code_in.weight"].shape[1] // (sum(levels) + 1),
        "code_head_dim": sd["code_head.weight"].shape[1],
        "vision": vision_config_from_state_dict(sd),
    }


def build_patcher(sd, model_config, model_options={}):
    """comfy.sd.load_diffusion_model_state_dict with a given config in place of detection. sd: the
    model's own keys."""
    mm = comfy.model_management
    parameters = comfy.utils.calculate_parameters(sd)
    weight_dtype = comfy.utils.weight_dtype(sd)
    load_device = model_options.get("load_device", mm.get_torch_device())
    offload_device = model_options.get("offload_device", mm.unet_offload_device())
    dtype = model_options.get("dtype", None)
    if dtype is None:
        unet_dtype = mm.unet_dtype(model_params=parameters, supported_dtypes=list(model_config.supported_inference_dtypes), weight_dtype=weight_dtype)
    else:
        unet_dtype = dtype
    manual_cast_dtype = mm.unet_manual_cast(unet_dtype, load_device, model_config.supported_inference_dtypes)
    model_config.set_inference_dtype(unet_dtype, manual_cast_dtype, device=load_device)
    if model_options.get("fp8_optimizations", False):
        model_config.optimizations["fp8"] = True

    model = model_config.get_model(sd, "")
    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device, fast_disk=comfy.storage.state_dict_fast_disk(sd))
    if not mm.is_device_cpu(offload_device):
        model.to(offload_device)
    model.load_model_weights(sd, "", assign=patcher.is_dynamic())
    return patcher


def _model_patcher(sd, model_options):
    """sd: a whole checkpoint -> the model's patcher."""
    if MODEL_PREFIX + "code_in.weight" not in sd or MODEL_PREFIX + "language_model.layers.0.self_attn.q_proj.weight" not in sd:
        raise ValueError("not an Ostris MGIT checkpoint (needs model.code_in.* and model.language_model.layers): the model is ostris_mgit_preview.safetensors from https://huggingface.co/ostris/ostris_mgit_preview")
    sd = {k[len(MODEL_PREFIX):]: v for k, v in sd.items() if k.startswith(MODEL_PREFIX) and not k[len(MODEL_PREFIX):].startswith(SKIPPED_PREFIXES)}
    model_config = OstrisMGITConfig(unet_config_from_state_dict(sd))
    # constructor arguments, not weights
    sd.pop("code_levels")
    sd.pop("code_groups", None)
    return build_patcher(sd, model_config, model_options)


def load_model(path: str, model_options={}):
    """the model alone: what comfy calls to build the patcher again"""
    patcher = _model_patcher(comfy.utils.load_torch_file(path), model_options)
    patcher.cached_patcher_init = (load_model, (path, model_options))
    return patcher


def load_checkpoint(path: str, model_options={}):
    """An Ostris MGIT all in one checkpoint -> (model patcher, the prompt tokenizer as a CLIP, the
    latent_di tokenizer as a VAE)."""
    sd = comfy.utils.load_torch_file(path)
    tokenizer = {k[len(TOKENIZER_PREFIX):]: v for k, v in sd.items() if k.startswith(TOKENIZER_PREFIX)}
    if not tokenizer:
        raise ValueError(
            "this Ostris MGIT checkpoint has no tokenizer in it (no tokenizer_di.* tensors): it was saved before the all in one format. "
            "Load it in ai-toolkit (arch ostris_mgit, with model_kwargs.tokenizer_path) and save it again, or use ostris_mgit_preview.safetensors from https://huggingface.co/ostris/ostris_mgit_preview."
        )
    patcher = _model_patcher(sd, model_options)
    patcher.cached_patcher_init = (load_model, (path, model_options))
    return patcher, text_tokenizer_clip(), MGITVAE(tokenizer)


def text_tokenizer_clip():
    """The prompt tokenizer as a comfy "text encoder": the tokenizer and its chat template, no weights. The ids go
    out in the conditioning (text_input_ids); the text runs inside the model."""
    target = comfy.supported_models_base.ClipTarget(
        comfy.text_encoders.hidream_o1.HiDreamO1Tokenizer,
        comfy.text_encoders.hidream_o1.HiDreamO1TE,
    )
    return comfy.sd.CLIP(
        target,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        tokenizer_data={},
        parameters=0,
        state_dict={"_hidream_o1_te_sentinel": torch.zeros(1)},
        model_options={},
    )


def text_ids(conditioning) -> torch.Tensor:
    """the CLIP's conditioning -> (1, T) ids of [chat(prompt) <|boi_token|>]: its trailing
    timestep token has no place in this model."""
    if not conditioning:
        raise ValueError("MGIT Sampler: empty conditioning")
    ids = conditioning[0][1].get("text_input_ids")
    if ids is None:
        raise ValueError("MGIT Sampler: this model takes the CLIP of MGIT Checkpoint Loader in CLIP Text Encode")
    ids = ids.reshape(1, -1).long()
    if int(ids[0, -1]) == TMS_TOKEN_ID:
        ids = ids[:, :-1]
    return ids
