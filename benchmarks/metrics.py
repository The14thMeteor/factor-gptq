"""Paired article bootstrap shared by the archive and fresh exports."""

import math

import numpy as np

from inputs import SHAPES


def _article_losses(sums, panel):
    count, size = SHAPES[panel]
    losses = np.asarray(sums, dtype=np.float64) / (size - 1)
    if losses.shape != (count,) or not np.isfinite(losses).all() or losses.min() < 0:
        raise ValueError(f"Invalid article losses for {panel}")
    return losses


def perplexities(sums):
    return {
        p: math.exp(_article_losses(sums[p], p).mean())
        for p in ("official", "reserved")
    }


def paired(reference, candidate, panel, baseline="dense"):
    count, _ = SHAPES[panel]
    a, b = _article_losses(reference, panel), _article_losses(candidate, panel)
    delta = b - a
    rng = np.random.Generator(np.random.PCG64(20261219))
    means = rng.choice(delta, size=(10_000, count), replace=True).mean(axis=1)
    upper = math.exp(np.quantile(means, 0.95, method="linear"))
    return {
        f"{baseline}_ppl": math.exp(a.mean()),
        "candidate_ppl": math.exp(b.mean()),
        "ratio": math.exp(delta.mean()),
        "upper95": upper,
        "passed": upper <= 1.01,
    }


def compare(reference, candidate, baseline="dense"):
    panels = {
        p: paired(reference[p], candidate[p], p, baseline)
        for p in ("official", "reserved")
    }
    return dict(panels=panels, passed=all(v["passed"] for v in panels.values()))
