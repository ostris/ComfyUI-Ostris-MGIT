# ComfyUI-Ostris-MGIT

ComfyUI nodes for **Ostris MGIT**, a text-to-image model that is not a diffusion model: the image is a
grid of discrete codes that a transformer fills in by masked decoding. No noise, no timestep. The
model card explains the architecture and the sampler: [ostris/ostris_mgit_preview](https://huggingface.co/ostris/ostris_mgit_preview).

## Install

1. Clone this repo into `ComfyUI/custom_nodes`.
2. Download `ostris_mgit_preview.safetensors` from [ostris/ostris_mgit_preview](https://huggingface.co/ostris/ostris_mgit_preview) into
   `ComfyUI/models/checkpoints`.

That one file is all the model needs, and MGIT Checkpoint Loader loads it. It is all in one, bf16
(ai-toolkit's save of its `ostris_mgit` arch, as it is). The code layout is read from the file (32 px
or 16 px tokens of 8 codes per 16 px position).

| keys | what |
|---|---|
| `model.language_model.*`, `model.code_*` | the model: the Qwen3 transformer blocks and the code layers |
| `model.visual.*` | the stack's Qwen3-VL vision tower. Loaded with the model, not run by the sampler yet |
| `tokenizer_di.*` | the image tokenizer ([Ostris Tokenizer DI16 v1](https://huggingface.co/ostris/ostris_tokenizer_di16_v1), its taef2 inside): the VAE output |

A checkpoint saved before the all in one format (no `tokenizer_di.*`) is refused: load it in ai-toolkit
and save it again. One without the vision tower still loads.

## Workflow

Drag `example_workflow.json` into ComfyUI. It loads `ostris_mgit_preview.safetensors`.

```
MGIT Checkpoint Loader -> model, clip, vae
CLIPTextEncode x2 (the loader's clip) -> positive / negative
Empty Latent Image (core) -> latent_image
MGIT Sampler -> VAE Decode (core, the loader's vae) -> image
```

The text runs inside the model: the CLIP output is only the tokenizer and its chat
template. The sampler reads only the batch and the pixel size from `latent_image` (spatial size x
`downscale_ratio_spacial`, 8 for Empty Latent Image), snapped down to a multiple of the model's token
size. Its output LATENT is codes: `samples` is int64 `(B, 8, H/16, W/16)`. Connect the VAE to the
sampler for live previews (they follow comfy's preview setting; none = off).

The tokenizer uses comfy's VAE type, so the core VAE Decode and VAE Encode nodes work with it (Encode
center-crops to 16 px; decoding an encoded image is the tokenizer's ceiling). Other VAE nodes (tiled
decode etc.) do not, and a regular comfy VAE is refused by MGIT Sampler.

## MGIT Sampler

The inputs are ai-toolkit's sample settings: steps, guidance, `sample_order`, `sample_temperature`,
`sample_temperature_end`, `second_pass`.

| input | default | meaning |
|---|---|---|
| seed | 42 | seeds every draw (codes and lock order) |
| pass_1_steps | 30 | masked decode steps: all masked at first, a share locked per step |
| pass_2_steps | 0 | redraw pass: every cell once more in lock order, an equal share per step. 0 = off |
| order | halton | which cells pass 1 locks first. Cell orders: `halton` (low-discrepancy over row / col / group: cells locked in one step sit far apart, arXiv 2503.17076), `confidence` (draw log prob + annealed Gumbel), `random`. Token orders (whole tokens): `raster`, `spiral_in` (border ring inward, clockwise), `center_out`. A model draws best in the orders its training masked with (`mask_methods`) |
| schedule | cosine | units locked per pass 1 step: `cosine` (few at first, ai-toolkit's) or `linear` |
| cfg | 3.5 | logit CFG against the negative; 1.0 skips it |
| temperature | 1.0 | divides the logits of the first step's draws. 1.0 = the model's own probabilities, lower = less random, 0 = best pick |
| temperature_end | 0.0 | the temperature of pass 1's last step, and of pass 2. Equal to `temperature` = constant |
| temperature_curve | linear | the path from `temperature` to `temperature_end`, see below |
| temperature_shift (advanced) | 3.0 | how far `more_random` / `less_random` bend away from linear; 1.0 is linear |
| masked_choice_temperature (advanced) | 4.5 | order `confidence` only: Gumbel noise on the lock ranking, annealed to 0 over pass 1 |
| top_k / top_p | 0 / 1.0 | per-draw filters, off at these values. `top_k` 1 is the best pick whatever the temperature |

### Temperature curves

`progress` runs 0 to 1 over pass 1; the temperature is `temperature + (temperature_end -
temperature) * mix(progress)`.

| curve | mix | from 1 to 0 at steps 0%, 25%, 50%, 75%, 100% (shift 3) |
|---|---|---|
| `linear` | `progress` (ai-toolkit's `sample_temperature_end`) | 1.00, 0.75, 0.50, 0.25, 0.00 |
| `more_random` | `progress / (shift - (shift - 1) * progress)`: holds near the start, falls late | 1.00, 0.90, 0.75, 0.50, 0.00 |
| `less_random` | `shift * progress / (1 + (shift - 1) * progress)`: falls early, levels off | 1.00, 0.50, 0.25, 0.10, 0.00 |
| `cosine` | `(1 - cos(pi * progress)) / 2`: slow at both ends | 1.00, 0.85, 0.50, 0.15, 0.00 |

Most cells lock late (cosine schedule), so `more_random` keeps the bulk of the draws random and
`less_random` makes all but the first few near best-pick. ai-toolkit's own samples are `linear`.
