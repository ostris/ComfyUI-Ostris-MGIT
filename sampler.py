"""ai-toolkit's MGIT sampler (ostris_mgit's _sample_codes, the same schedule), batched.

Pass 1 starts all masked; every step draws all masked cells, then locks some of them: ORDERS picks
which (halton: a fixed low-discrepancy order; confidence: the draw's log prob + Gumbel noise scaled
by masked_choice_temperature, annealed to 0) and SCHEDULES how many per step. The draw's temperature
runs from temperature to temperature_end over pass 1 along one of TEMPERATURE_CURVES. Pass 2 draws
every cell once more in the order they were locked, an equal share per step, masked and drawn from
one forward with every other cell in view, at temperature_end. CFG is on the logits. The cpu
generator is consumed in ai-toolkit's order, so batch 1 draws the same numbers for a seed.
"""

import math
from typing import Callable, Optional

import torch

DRAW_CHUNK = 2048  # cells per logits chunk


def _top_k_top_p(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        sorted_logits = sorted_logits.masked_fill(probs.cumsum(-1) - probs > top_p, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


def _gather(states: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """states (B, n, D), cells (B, f) -> (B * f, D)"""
    return states.gather(1, cells[..., None].expand(-1, -1, states.shape[-1])).flatten(0, 1)


def draw_cells(head, states, states_uncond, cells, cfg, temperature, top_k, top_p, generator):
    """states (B, n, head_dim) per cell, cells (B, f): the cells to draw -> (their drawn codes, the log
    prob of each draw), both (B, f). fp32 logits, as ai-toolkit's ostris_mgit draws."""
    batch, count = cells.shape
    flat = _gather(states, cells)
    flat_uncond = None if states_uncond is None else _gather(states_uncond, cells)
    temperature = max(temperature, 1e-5)
    filtered = top_k > 0 or 0.0 < top_p < 1.0
    picked, conf = [], []
    for start in range(0, flat.shape[0], DRAW_CHUNK):
        rows = slice(start, start + DRAW_CHUNK)
        # through the module, so comfy's casting / patches apply
        logits = head(flat[rows]).float()
        if flat_uncond is not None:
            logits_uncond = head(flat_uncond[rows]).float()
            logits.sub_(logits_uncond).mul_(cfg).add_(logits_uncond)
        if temperature != 1.0:
            logits.div_(temperature)
        if filtered:
            logits = _top_k_top_p(logits, top_k, top_p)
        probs = torch.softmax(logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        total = cumulative[:, -1:]
        u = torch.rand(probs.shape[0], 1, generator=generator).to(probs.device) * total
        # right: a draw of exactly 0 must not land on a leading code of no probability
        idx = torch.searchsorted(cumulative, u, right=True).clamp_(max=probs.shape[-1] - 1)
        picked.append(idx[:, 0])
        conf.append((probs.gather(-1, idx).float() / total)[:, 0].clamp_min(1e-30).log())
    return torch.cat(picked).view(batch, count), torch.cat(conf).view(batch, count)


class CellLayout:
    """Where the sampler's flat cells sit. raster (n,): each flat cell's index on the code grid
    (y * w + x) * groups + g; side: code positions per token side."""

    def __init__(self, raster: torch.Tensor, h: int, w: int, groups: int, side: int):
        self.h, self.w, self.groups, self.side = h, w, groups, side
        self.y = raster // (w * groups)
        self.x = raster // groups % w
        self.g = raster % groups
        self.rows, self.cols = h // side, w // side
        self.token = (self.y // side) * self.cols + self.x // side
        self.token_cells = side * side * groups


# name: unit. "cell" orders lock single cells (masks like training's), "token" orders whole tokens
ORDERS = {
    "halton": "cell",  # a low-discrepancy sequence over (row, col, group): cells locked together sit far apart (default)
    "confidence": "cell",  # the draw's log prob + annealed Gumbel noise (ai-toolkit's)
    "random": "cell",  # uniformly random cells: the training masks exactly
    "raster": "token",  # tokens in reading order
    "spiral_in": "token",  # the border ring first, clockwise, then the next ring in
    "center_out": "token",  # spiral_in reversed: the centre first, outward
}
SCHEDULES = ("cosine", "linear")
# how the draw's temperature moves from temperature to temperature_end over pass 1
TEMPERATURE_CURVES = (
    "linear",  # an equal change per step (ai-toolkit's sample_temperature_end)
    "more_random",  # holds near the start value, then falls: temperature_shift 3 is 3/4 of the way back at the midpoint
    "less_random",  # falls early, then levels off: temperature_shift 3 is 1/4 of the way back at the midpoint
    "cosine",  # slow at both ends, fastest in the middle
)


def _radical_inverse(index: torch.Tensor, base: int) -> torch.Tensor:
    index = index.clone()
    out = torch.zeros(index.shape, dtype=torch.float64)
    scale = 1.0
    while bool((index > 0).any()):
        scale /= base
        out += scale * (index % base).double()
        index //= base
    return out


def halton_rank(layout: CellLayout, batch: int, generator: torch.Generator) -> torch.Tensor:
    """(B, n) rank per flat cell: when a Halton sequence in (row, col, group) first lands on it, under a
    random shift per row (Cranley-Patterson), so the seed changes the order but not its spread."""
    n = layout.h * layout.w * layout.groups
    count = 8 * n
    index = torch.arange(1, count + 1)
    points = torch.stack([_radical_inverse(index, base) for base in (2, 3, 5)])  # (3, count)
    sizes = torch.tensor([layout.h, layout.w, layout.groups], dtype=torch.float64)[:, None]
    ranks = []
    for _ in range(batch):
        shifted = (points + torch.rand(3, 1, generator=generator, dtype=torch.float64)) % 1
        y, x, g = (shifted * sizes).long().unbind(0)
        cell = (y * layout.w + x) * layout.groups + g
        # a cell the sequence never reached goes last, in random order
        first = count + torch.rand(n, generator=generator, dtype=torch.float64)
        first.scatter_reduce_(0, cell, torch.arange(count, dtype=torch.float64), reduce="amin")
        ranks.append(first)
    return torch.stack(ranks)


def spiral_rank(rows: int, cols: int) -> torch.Tensor:
    """(rows * cols,) rank per token: ring by ring from the border, each ring clockwise from its top left."""
    r = torch.arange(rows).repeat_interleave(cols)
    c = torch.arange(cols).repeat(rows)
    ring = torch.minimum(torch.minimum(r, c), torch.minimum(rows - 1 - r, cols - 1 - c))
    top, left, bottom, right = ring, ring, rows - 1 - ring, cols - 1 - ring
    width, height = right - left, bottom - top
    along = torch.where(
        r == top, c - left,
        torch.where(c == right, width + (r - top),
                    torch.where(r == bottom, width + height + (right - c), 2 * width + height + (bottom - r))),
    )
    return ring * rows * cols + along


def static_rank(order: str, layout: CellLayout, batch: int, generator: torch.Generator) -> torch.Tensor:
    """(B, n) rank per flat cell for the orders fixed before sampling; lower locks first. A token
    order gives every cell of a token the token's rank."""
    if order == "random":
        return torch.rand(batch, layout.token.shape[0], generator=generator)
    if order == "halton":
        return halton_rank(layout, batch, generator).float()
    if order == "raster":
        token_rank = torch.arange(layout.rows * layout.cols)
    elif order == "spiral_in":
        token_rank = spiral_rank(layout.rows, layout.cols)
    elif order == "center_out":
        token_rank = -spiral_rank(layout.rows, layout.cols)
    else:
        raise ValueError(f"unknown order {order!r}, one of {list(ORDERS)}")
    return token_rank[layout.token].float()[None].expand(batch, -1)


def units_left(schedule: str, units: int, step: int, steps: int) -> int:
    """units still masked after pass 1 step `step` (0 based)"""
    progress = (step + 1) / steps
    if schedule == "linear":
        return int(units * (1 - progress))
    return int(units * math.cos(math.pi / 2 * progress))


def temperature_mix(curve: str, shift: float, progress: float) -> float:
    """progress 0..1 through pass 1 -> how far the temperature has moved from start (0) to end (1).
    more_random / less_random are the timestep shift formula on either side of the diagonal; shift 1
    is linear."""
    shift = max(float(shift), 1.0)
    if curve == "more_random":
        return progress / (shift - (shift - 1.0) * progress)
    if curve == "less_random":
        return shift * progress / (1.0 + (shift - 1.0) * progress)
    if curve == "cosine":
        return (1.0 - math.cos(math.pi * progress)) / 2.0
    return progress


def step_temperature(start: float, end: float, step: int, steps: int, curve: str = "linear", shift: float = 3.0) -> float:
    """the draw temperature of pass 1 step `step` (0 based): start on the first step, end on the last"""
    if steps < 2 or end == start:
        return max(start, 1e-5)
    return max(start + (end - start) * temperature_mix(curve, shift, step / (steps - 1)), 1e-5)


@torch.no_grad()
def sample_codes(
    states_fn: Callable,  # (codes (B, n), known (B, n)) -> (states, states_uncond or None), each (B, n, head_dim)
    head,
    batch: int,
    cells: int,  # n per image
    device,
    pass_1_steps: int,
    pass_2_steps: int,
    cfg: float,
    temperature: float,
    top_k: int,
    top_p: float,
    masked_choice_temperature: float,
    generator: torch.Generator,
    callback: Optional[Callable] = None,  # (step, total, preview codes (B, n)); preview = every cell drawn
    order: str = "halton",
    schedule: str = "cosine",
    layout: Optional[CellLayout] = None,  # needed by every order but confidence and random
    temperature_end: Optional[float] = None,  # None: temperature on every step
    temperature_curve: str = "linear",
    temperature_shift: float = 3.0,
) -> torch.Tensor:
    if order not in ORDERS or schedule not in SCHEDULES or temperature_curve not in TEMPERATURE_CURVES:
        raise ValueError(f"order must be one of {list(ORDERS)}, schedule one of {list(SCHEDULES)}, temperature_curve one of {list(TEMPERATURE_CURVES)}")
    if temperature_end is None:
        temperature_end = temperature
    n = cells
    codes = torch.zeros((batch, n), dtype=torch.long, device=device)
    locked = torch.zeros((batch, n), dtype=torch.bool, device=device)
    lock_step = torch.zeros((batch, n), device=device)
    unit = layout.token_cells if ORDERS[order] == "token" else 1
    units = n // unit
    steps_1 = max(1, min(int(pass_1_steps), units))
    steps_2 = max(0, min(int(pass_2_steps), n))
    total = steps_1 + steps_2
    rank = None if order == "confidence" else static_rank(order, layout, batch, generator).to(device)

    for s in range(steps_1):
        states, states_uncond = states_fn(codes, locked)
        free_count = n - int(locked[0].sum())  # the same on every row
        free = (~locked).nonzero()[:, 1].view(batch, free_count)  # row major: each row's free cells in order
        step_temp = step_temperature(temperature, temperature_end, s, steps_1, temperature_curve, temperature_shift)
        picked, conf = draw_cells(head, states, states_uncond, free, cfg, step_temp, top_k, top_p, generator)
        del states, states_uncond
        # 0 left after the last step; at least one unit locks per step
        free_units = free_count // unit
        left = min(units_left(schedule, units, s, steps_1), free_units - 1) if s < steps_1 - 1 else 0
        if rank is None:
            anneal = 1 - (s + 1) / steps_1
            g = torch.rand(batch, free_count, generator=generator).clamp_(1e-20, 1 - 1e-7)
            noise = -torch.log(-torch.log(g)).to(device)
            priority = conf + masked_choice_temperature * anneal * noise
        else:
            # every cell of a token shares its rank, so whole tokens lock
            priority = -rank.gather(1, free)
        keep = priority.topk((free_units - left) * unit, dim=1).indices
        new = free.gather(1, keep)
        if callback is not None:
            callback(s, total, codes.scatter(1, free, picked))
        codes.scatter_(1, new, picked.gather(1, keep))
        locked.scatter_(1, new, True)
        lock_step.scatter_(1, new, float(s))

    if steps_2:
        # the cells in the order they were locked, an equal share of them per step masked again and drawn
        # with every other cell in view: the last step's temperature
        order = (lock_step + torch.rand(batch, n, generator=generator).to(device)).argsort(1)
        for s in range(steps_2):
            redo = order[:, s * n // steps_2 : (s + 1) * n // steps_2]
            if redo.shape[1] == 0:
                continue
            known = torch.ones((batch, n), dtype=torch.bool, device=device)
            known.scatter_(1, redo, False)
            states, states_uncond = states_fn(codes, known)
            codes.scatter_(1, redo, draw_cells(head, states, states_uncond, redo, cfg, max(temperature_end, 1e-5), top_k, top_p, generator)[0])
            del states, states_uncond
            if callback is not None:
                callback(steps_1 + s, total, codes)
    return codes
