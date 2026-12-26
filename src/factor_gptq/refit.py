"""Refit existing INT4 group scales using the layer's diagonal and Nyström factor."""

import torch
import torch.nn.functional as F


def refit_rows(width, groups, rank):
    """Bound the largest batched FP32 temporary to about 32 MiB."""
    size = groups if groups <= 2 * rank else rank
    return max(1, min(256, (1 << 23) // max(width, groups * rank, size * size)))


def _solve(diag, v, rhs):
    """Solve (diag + V Vᵀ) δ = rhs independently for each output row."""
    if v.size(1) <= 2 * v.size(2):
        gram = v @ v.mT
        gram.diagonal(dim1=-2, dim2=-1).add_(diag)
        return torch.linalg.solve_ex(gram, rhs)
    # For many small groups, solve in rank space instead of allocating G².
    # Without damping, D can vanish even when H is nonsingular. Retain
    # those rows rather than dividing by zero or constructing a large Gram.
    singular = diag.eq(0)
    diag = diag.masked_fill(singular, 1)
    scaled = v / diag.unsqueeze(-1)
    gram = v.mT @ scaled
    gram.diagonal(dim1=-2, dim2=-1).add_(1)
    z, info = torch.linalg.solve_ex(gram, scaled.mT @ rhs)
    return (rhs - v @ z) / diag.unsqueeze(-1), info.masked_fill(singular.any(-1), 1)


def _fit(weight, codes, initial, d, u):
    """One tile of rows. Each column of B is one original, scaled code group."""
    s = initial.float()
    b = codes * s.unsqueeze(-1)
    residual = weight.float().view_as(b) - b
    diag = (b.square() * d).sum(-1)
    v = (b.transpose(0, 1) @ u).transpose(0, 1)  # Bᵀ U
    # A zero-code group has no effect. Fix its relative change at zero.
    diag.masked_fill_(b.abs().sum(-1) == 0, 1)
    rhs = (b * residual * d).sum(-1, keepdim=True)
    projected = residual.flatten(1) @ u.flatten(0, 1)
    rhs.add_(v @ projected.unsqueeze(-1))
    del b, residual

    step, info = _solve(diag, v, rhs)
    candidate = (s * (1 + step.squeeze(-1).clamp_(-0.2, 0.2))).to(initial.dtype)
    # Clipping and storage rounding can undo the improvement. Check the actual
    # scale change against the same quadratic, without replaying activations.
    delta = (candidate.float() - s) / s
    gain = (delta * (2 * rhs.squeeze(-1) - diag * delta)).sum(-1)
    gain -= (delta.unsqueeze(1) @ v).square().sum((1, 2))
    keep = info.eq(0) & (gain > 0) & gain.isfinite() & (candidate > 0).all(-1)
    if weight.dtype in (torch.bfloat16, torch.float16):
        # Rounding code × scale to the layer dtype can reverse a small gain.
        def stored_loss(scale):
            q = (codes * scale.float().unsqueeze(-1)).to(weight.dtype)
            error = weight.float().view_as(q) - q
            proj = error.flatten(1) @ u.flatten(0, 1)
            return (error.square() * d).sum((1, 2)) + proj.square().sum(1)

        keep &= stored_loss(candidate) < stored_loss(s)
    return torch.where(keep[:, None], candidate, initial)


@torch.no_grad()
def refit_scales_(weight, values, scales, diagonal, factor, group_size, damping):
    """Update scales in original column order. Integer codes stay read-only.

    LLM Compressor supplies dequantized FP32 values instead of integer codes.
    Recover the codes from their original grid and write back the new grid.
    """
    width = weight.size(1)
    size = min(group_size, width)
    pad = -width % size
    groups = scales.size(1)
    rows = refit_rows(width + pad, groups, factor.size(1))
    with torch.autocast(weight.device.type, enabled=False):
        ridge = damping * (diagonal + factor.square().sum(-1)).mean()
        d = diagonal + ridge
        if pad:
            d = F.pad(d, (0, pad))
            factor = F.pad(factor, (0, 0, 0, pad))
        d = d.view(groups, size)
        u = factor.view(groups, size, -1)
        for start in range(0, len(weight), rows):
            sl = slice(start, start + rows)
            w, q, s = weight[sl], values[sl], scales[sl]
            if pad:
                w, q = F.pad(w, (0, pad)), F.pad(q, (0, pad))
            codes = q.view(-1, groups, size)
            if values.is_floating_point():
                codes = (codes / s.masked_fill(s == 0, 1).unsqueeze(-1)).round_()
            s.copy_(_fit(w, codes, s, d, u))
            if values.is_floating_point():
                values[sl].copy_((codes * s.unsqueeze(-1)).flatten(1)[:, :width])
