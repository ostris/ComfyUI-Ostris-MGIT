"""ComfyUI nodes for Ostris MGIT (https://huggingface.co/ostris/ostris_mgit_preview; ai-toolkit's ostris_mgit arch): Qwen3 blocks as a masked-decode writer of
latent_di (di16) codes. MGIT Checkpoint Loader (checkpoints) loads the trainer's all in one save: the
model (with its vision tower), the prompt tokenizer as the CLIP (the text runs inside the model) and
the latent_di tokenizer as the VAE.

The LATENT these nodes pass is codes, not a diffusion latent: samples (B, groups, H / 16, W / 16)
int64 code ids on the tokenizer's grid. The tokenizer rides comfy's VAE type, so the core VAE Decode
/ VAE Encode nodes turn codes into images and back.
"""

import math

import torch
from typing_extensions import override

import comfy.model_management
import comfy.utils
import folder_paths
import latent_preview
from comfy.cli_args import LatentPreviewMethod, args
from comfy_api.latest import ComfyExtension, io

from .latent_di import MGITVAE
from .model import OstrisMGIT, load_checkpoint, text_ids
from .sampler import DRAW_CHUNK, ORDERS, SCHEDULES, TEMPERATURE_CURVES, CellLayout, sample_codes

CATEGORY = "Ostris/MGIT"
DI16_COMPRESSION = 16  # px per code position
DI16_GROUPS = 8  # codes per position


class MGITCheckpointLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MGITCheckpointLoader",
            display_name="MGIT Checkpoint Loader",
            category=CATEGORY,
            description=(
                "Loads an Ostris MGIT checkpoint from checkpoints (ostris_mgit_preview.safetensors, from https://huggingface.co/ostris/ostris_mgit_preview): one file with the model, "
                "its vision tower and the latent_di tokenizer. The text runs inside the model: the CLIP output is its tokenizer, for CLIP "
                "Text Encode. The VAE output is the latent_di tokenizer: codes <-> images with the core VAE Decode / VAE Encode."
            ),
            inputs=[
                io.Combo.Input("ckpt_name", options=folder_paths.get_filename_list("checkpoints")),
                io.Combo.Input("weight_dtype", options=["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"], advanced=True),
            ],
            outputs=[io.Model.Output(), io.Clip.Output(), io.Vae.Output()],
        )

    @classmethod
    def execute(cls, ckpt_name, weight_dtype="default") -> io.NodeOutput:
        model_options = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2
        path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        model, clip, vae = load_checkpoint(path, model_options)
        if vae.compression != DI16_COMPRESSION or vae.groups != DI16_GROUPS:
            raise ValueError(f"MGIT Checkpoint Loader supports the di16 tokenizer ({DI16_GROUPS} codes per {DI16_COMPRESSION} px), {ckpt_name} has {vae.groups} per {vae.compression} px")
        return io.NodeOutput(model, clip, vae)


class MGITSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MGITSampler",
            display_name="MGIT Sampler",
            category=CATEGORY,
            description=(
                "ai-toolkit's MGIT masked decode. Pass 1 starts all masked and every step draws the masked cells, then locks a share of "
                "them (order picks which, schedule how many). The draw temperature runs from temperature to temperature_end over pass 1. "
                "Pass 2 redraws every cell once more in the order they were locked, an equal share per step."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True, tooltip="Seeds every random draw: the codes and the lock order."),
                io.Int.Input("pass_1_steps", default=30, min=1, max=10000, tooltip="Steps of the masked decode: ai-toolkit's sample steps."),
                io.Int.Input("pass_2_steps", default=0, min=0, max=10000, tooltip="Steps of the redraw pass; 0 skips it (ai-toolkit's second_pass off)."),
                io.Combo.Input("order", options=list(ORDERS), default="halton", tooltip=(
                    "Which cells pass 1 locks first. halton (default, the model's sample_order): a low-discrepancy sequence, so the cells locked "
                    "in one step sit far apart. confidence: the most confident draws, with masked_choice_temperature noise. random: uniformly "
                    "random cells. These three mask single cells. raster / spiral_in / center_out lock whole tokens in a fixed order (reading "
                    "order, border ring inward, centre outward). A model draws best in the orders its training masked with (mask_methods).")),
                io.Combo.Input("schedule", options=list(SCHEDULES), default="cosine", tooltip=(
                    "How many cells or tokens pass 1 locks per step. cosine: few at first, more later (ai-toolkit's). linear: an equal share per step.")),
                io.Float.Input("cfg", default=3.5, min=0.0, max=100.0, step=0.1, round=0.01, tooltip="Logit CFG against the negative. 1.0 skips the negative."),
                io.Float.Input("temperature", default=1.0, min=0.0, max=10.0, step=0.01, tooltip=(
                    "Divides the logits of the first step's draws. 1.0 draws from the model's own probabilities, lower is less random, 0 is the best pick.")),
                io.Float.Input("temperature_end", default=0.0, min=0.0, max=10.0, step=0.01, tooltip=(
                    "The temperature of the last step of pass 1, and of pass 2. Equal to temperature: one temperature throughout.")),
                io.Combo.Input("temperature_curve", options=list(TEMPERATURE_CURVES), default="linear", tooltip=(
                    "How the temperature moves from temperature to temperature_end over pass 1. linear: an equal change per step (ai-toolkit's). "
                    "more_random: holds near the start value, then falls late. less_random: falls early, then levels off near the end value. "
                    "cosine: slow at both ends, fastest in the middle.")),
                io.Float.Input("temperature_shift", default=3.0, min=1.0, max=100.0, step=0.1, advanced=True, tooltip=(
                    "more_random / less_random only: how far the curve bends away from linear. 1.0 is linear; at 3.0 the midpoint step is 3/4 "
                    "(more_random) or 1/4 (less_random) of the way back to the start value.")),
                io.Float.Input("masked_choice_temperature", default=4.5, min=0.0, max=100.0, step=0.1, advanced=True, tooltip="order confidence only: Gumbel noise on the lock ranking in pass 1, annealed to 0 over the steps. 0 locks purely by confidence."),
                io.Int.Input("top_k", default=0, min=0, max=1000000, tooltip="Keep only the k most likely codes per draw; 0 is off, 1 is the best pick whatever the temperature."),
                io.Float.Input("top_p", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="Nucleus cut per draw; 1.0 is off."),
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Latent.Input("latent_image", tooltip="Empty Latent Image: only its pixel size and batch are read, the size snapped down to a multiple of the model's token (32 or 16 px)."),
                io.Vae.Input("vae", optional=True, tooltip="MGIT Checkpoint Loader's VAE: decodes the codes for the live preview. Without it there is no preview."),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, seed, pass_1_steps, pass_2_steps, order, schedule, cfg, temperature, temperature_end, temperature_curve, temperature_shift,
                masked_choice_temperature, top_k, top_p, positive, negative, latent_image, vae=None) -> io.NodeOutput:
        patcher = model
        dm = patcher.model.diffusion_model
        if not isinstance(dm, OstrisMGIT):
            raise ValueError("MGIT Sampler needs a model from MGIT Checkpoint Loader")
        # any latent gives the pixel size: spatial size x its downscale ratio; codes (int) are 16 px a position
        samples = latent_image["samples"]
        ratio = latent_image.get("downscale_ratio_spacial", 8 if samples.is_floating_point() else DI16_COMPRESSION)
        batch = samples.shape[0]
        groups = DI16_GROUPS
        side = math.isqrt(dm.code_cells // groups)
        if dm.code_groups != groups or side * side * groups != dm.code_cells:
            raise ValueError(f"the model has {dm.code_cells} cells per token in groups of {dm.code_groups}, which is no square of {groups}-code positions: not the di16 layout")
        token_px = side * DI16_COMPRESSION
        rows, cols = samples.shape[-2] * ratio // token_px, samples.shape[-1] * ratio // token_px
        if rows < 1 or cols < 1:
            raise ValueError(f"MGIT Sampler: the image must be at least {token_px} px a side")
        h, w = rows * side, cols * side
        cells = rows * cols * dm.code_cells
        use_cfg = cfg != 1.0
        if vae is not None and not isinstance(vae, MGITVAE):
            raise ValueError("MGIT Sampler: the vae input takes the VAE from MGIT Checkpoint Loader")
        preview = vae is not None and args.preview_method != LatentPreviewMethod.NoPreviews

        # the sampler's (B, cells) rows are the code grid in raster order
        def to_code_grid(codes):
            return codes.view(-1, h, w, groups)

        layout = CellLayout(torch.arange(h * w * groups), h, w, groups, side)

        # the model's own estimate for this token grid, plus the logits chunks of a draw
        memory = patcher.model.memory_required([batch, groups, rows, cols])
        memory += DRAW_CHUNK * dm.codebook_size * 16
        models = [patcher] + ([vae.patcher] if preview else [])
        comfy.model_management.load_models_gpu(models, memory_required=memory)
        device = patcher.load_device
        dtype = patcher.model.get_dtype_inference()

        pbar = comfy.utils.ProgressBar(max(1, pass_1_steps) + pass_2_steps)

        def callback(step, total, codes):
            image = None
            if preview:
                decoded = vae.decode_one(to_code_grid(codes[:1]))[0]
                image = latent_preview.preview_to_image(decoded.float().permute(1, 2, 0))
                image = ("JPEG", image, latent_preview.MAX_PREVIEW_RESOLUTION)
            pbar.update_absolute(step + 1, total, image)
            comfy.model_management.throw_exception_if_processing_interrupted()

        with comfy.model_management.cuda_device_context(device):
            try:
                patcher.pre_run()

                # the text runs once per prompt: every block's text keys / values
                def encode(conditioning):
                    ids = comfy.utils.repeat_to_batch_size(text_ids(conditioning), batch).to(device)
                    return dm.encode_text(ids, dtype)

                cond = encode(positive)
                uncond = encode(negative) if use_cfg else None

                def states_fn(codes, known):
                    shape = (batch, h, w, groups)
                    indices, known = codes.view(shape), known.view(shape)
                    states = dm.forward_image(indices, known, cond, dtype)
                    if uncond is None:
                        return states, None
                    return states, dm.forward_image(indices, known, uncond, dtype)

                generator = torch.Generator(device="cpu").manual_seed(int(seed))
                codes = sample_codes(
                    states_fn, dm.code_head, batch, cells, device, pass_1_steps, pass_2_steps, cfg, temperature, top_k, top_p,
                    masked_choice_temperature, generator, callback, order, schedule, layout, temperature_end, temperature_curve, temperature_shift,
                )
            finally:
                patcher.cleanup()

        return io.NodeOutput({"samples": to_code_grid(codes).permute(0, 3, 1, 2).contiguous().cpu(), "downscale_ratio_spacial": DI16_COMPRESSION})


class OstrisMGITExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return [MGITCheckpointLoader, MGITSampler]


async def comfy_entrypoint() -> OstrisMGITExtension:
    return OstrisMGITExtension()
