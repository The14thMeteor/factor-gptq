"""Single-layer W4 reference implementation. Scales use the original groups."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from .factor import FactorHessian, NystromSketch, effective_rank
from .refit import refit_scales_


@dataclass(frozen=True)
class QuantizedWeight:
    """Signed int4, even columns in the low nibble, one FP32 scale per group."""

    packed: Tensor
    scales: Tensor
    in_features: int
    group_size: int
    used_rtn: bool

    def dequantize(self, dtype: torch.dtype = torch.float32) -> Tensor:
        """Return [out_features, in_features] on the storage device."""
        pair = torch.stack((self.packed & 15, self.packed >> 4), dim=-1)
        codes = pair.flatten(1)[:, : self.in_features].to(torch.int8)
        codes = (codes ^ 8) - 8  # sign-extend each nibble
        group = torch.arange(self.in_features, device=codes.device) // self.group_size
        return (codes * self.scales[:, group]).to(dtype)


def _collect(inputs, width, rank, seed, device):
    sketch = None
    if rank is None:
        h = torch.zeros((width, width), device=device, dtype=torch.float32)
    else:
        sketch = NystromSketch.create(width, rank, seed, device)
    count = 0
    for x in (inputs,) if isinstance(inputs, Tensor) else inputs:
        if not isinstance(x, Tensor) or x.ndim == 0 or x.size(-1) != width:
            raise ValueError(f"calibration batches must have last dimension {width}")
        if not x.is_floating_point():
            raise TypeError("calibration activations must be floating point")
        x = x.reshape(-1, width).to(device=device, dtype=torch.float32)
        count += len(x)
        if sketch is None:
            h.addmm_(x.T, x, alpha=2)
        else:
            sketch.update(x)
    count = max(count, 1)
    if sketch is not None:
        if not (sketch.squares.isfinite().all() & sketch.product.isfinite().all()):
            raise ValueError("non-finite calibration statistics")
        return sketch.finish(count)
    if not h.isfinite().all():
        raise ValueError("non-finite calibration statistics")
    return h.div_(count)


def _round_block(target, upper, out, errors, costs, *, i1, scales, groups, codes):
    """Fixed-grid GPTQ, with one decision per column across all output rows."""
    grid = scales.index_select(1, groups[i1 : i1 + target.size(-1)])
    for j in range(target.size(-1)):
        w = target[0, :, j]
        scale = grid[:, j]
        code = (w / scale).round_().clamp_(-8, 7)
        codes[:, i1 + j] = code
        q = code * scale
        e = (w - q) / upper[0, j, j]
        out[0, :, j] = q
        errors[0, :, j] = e
        costs[0, :, j] = e.square()
        target[0, :, j + 1 :] -= e[:, None] * upper[0, j, j + 1 :]


def _dense_solve(w, h, block_size, damping, update):
    """Full-matrix control with identical damping, grouping and rounding."""
    diagonal = h.diagonal()
    dead = diagonal == 0
    if not dead.all():
        w[:, :, dead] = 0
        diagonal[dead] = 1
    diagonal.add_(damping * diagonal.mean())
    # The reordered Hessian is disposable. Reuse it for all three operations.
    info = h.new_empty((), dtype=torch.int32)
    torch.linalg.cholesky_ex(h, out=(h, info))
    if not info:
        torch.cholesky_inverse(h, out=h)
        torch.linalg.cholesky_ex(h, upper=True, out=(h, info))
    if info:
        h.zero_().fill_diagonal_(1)
    upper = h
    for start in range(0, len(h), block_size):
        end = min(start + block_size, len(h))
        sl = slice(start, end)
        out = w[:, :, sl]
        errors = torch.empty_like(out)
        update(
            out.clone(),
            upper[None, sl, sl],
            out,
            errors,
            torch.empty_like(out),
            i1=start,
        )
        w[:, :, end:] -= errors @ upper[sl, end:]
    return bool(info)


@torch.no_grad()
def quantize(
    weight: Tensor,
    inputs: Tensor | Iterable[Tensor],
    *,
    rank: int | None = 128,
    group_size: int = 128,
    block_size: int = 128,
    damping: float = 0.01,
    seed: int = 0,
    act_order: bool = True,
    refit_scales: bool = False,
) -> QuantizedWeight:
    """Calibrate and quantize one floating-point [out, in] weight to W4.

    Supply unpadded activations [..., in] or a one-pass iterable of batches.
    Use rank=None for dense GPTQ. Layers with width <= 2 * rank + 1 also
    stay dense. Inputs and weights are never modified.
    An empty calibration or failed factorization uses round-to-nearest (RTN).
    Set refit_scales to adjust group scales after rounding on factored layers.
    Dense layers and RTN fallbacks keep their original scales.
    """
    if weight.ndim != 2 or weight.numel() == 0 or not weight.is_floating_point():
        raise ValueError("weight must be a nonempty floating-point matrix")
    for name, value in (
        ("group_size", group_size),
        ("block_size", block_size),
        ("rank", rank),
    ):
        if name == "rank" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(damping) or damping < 0:
        raise ValueError("damping must be finite and nonnegative")
    if not isinstance(refit_scales, bool):
        raise ValueError("refit_scales must be a boolean")
    if refit_scales and rank is None:
        raise ValueError("refit_scales requires a positive rank")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not -(2**63) <= seed < 2**64
    ):
        raise ValueError("seed must be an integer in the torch.Generator seed range")

    rows, width = weight.shape
    device = weight.device
    with torch.autocast(device.type, enabled=False):
        size = min(group_size, width)
        pad = -width % size
        padded = F.pad(weight, (0, pad)) if pad else weight
        # Reduce max(abs(w)) without materializing the absolute values.
        scales = torch.linalg.vector_norm(
            padded.view(rows, -1, size).float(), ord=math.inf, dim=-1
        ).div_(7)
        del padded
        if not scales.isfinite().all():
            raise ValueError("non-finite weights")
        scales.masked_fill_(scales == 0, 1)

        h = _collect(inputs, width, effective_rank(width, rank), seed, device)
        if act_order:
            diagonal = (
                h.full_diagonal() if isinstance(h, FactorHessian) else h.diagonal()
            )
            perm = diagonal.argsort(descending=True)
            del diagonal  # A view would keep the unpermuted dense Hessian alive.
        else:
            perm = torch.arange(width, device=device)
        w = weight.index_select(1, perm).float().unsqueeze(0)
        codes = torch.empty((rows, width), device=device, dtype=torch.int8)
        update = partial(_round_block, scales=scales, groups=perm // size, codes=codes)
        stats = h if refit_scales and isinstance(h, FactorHessian) else None
        if isinstance(h, FactorHessian):
            h = FactorHessian(h.diagonal[perm][None], h.factor[perm][None])
            _, bad = h.solve(w, block_size, damping, update)
            used_rtn = bool(bad[0])
        else:
            # Match the column-major layout of PyTorch's Cholesky factors.
            h = h.index_select(0, perm)
            h = h.T.index_select(0, perm).T
            used_rtn = _dense_solve(w, h, block_size, damping, update)
        del w, h, update
        codes = codes.index_select(1, perm.argsort())
        if stats is not None and not used_rtn:
            refit_scales_(
                weight, codes, scales, stats.diagonal, stats.factor, size, damping
            )
        codes = codes.to(torch.uint8)
        if width % 2:
            codes = F.pad(codes, (0, 1))
        packed = (codes[:, ::2] & 15) | (codes[:, 1::2] << 4)
        return QuantizedWeight(packed, scales, width, group_size, used_rtn)
