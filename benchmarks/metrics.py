"""Paired article bootstrap shared by the archive and fresh exports."""

import math

import numpy as np

from inputs import SHAPES


def paired(reference, candidate, panel):
    count, size = SHAPES[panel]
    a, b = np.asarray([reference, candidate], dtype=np.float64) / (size - 1)
    if (
        a.shape != (count,)
        or not np.isfinite(a + b).all()
        or np.minimum(a, b).min() < 0
    ):
        raise ValueError(f"Invalid article losses for {panel}")
    delta = b - a
    rng = np.random.Generator(np.random.PCG64(20261219))
    means = rng.choice(delta, size=(10_000, count), replace=True).mean(axis=1)
    upper = math.exp(np.quantile(means, 0.95, method="linear"))
    return dict(
        dense_ppl=math.exp(a.mean()),
        candidate_ppl=math.exp(b.mean()),
        ratio=math.exp(delta.mean()),
        upper95=upper,
        passed=upper <= 1.01,
    )


def compare(reference, candidate):
    panels = {
        p: paired(reference[p], candidate[p], p) for p in ("official", "reserved")
    }
    return dict(panels=panels, passed=all(v["passed"] for v in panels.values()))
