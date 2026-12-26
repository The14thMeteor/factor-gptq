"""Check the fixed-code scale fit against an independent FP64 dense solve."""

import pytest
import torch

from factor_gptq import quantize
from factor_gptq.factor import NystromSketch
from factor_gptq.refit import refit_scales_


def dense_scales(weight, baseline, x, rank, seed, damping):
    """Construct the full damped Hessian and solve for absolute group scales."""
    size = baseline.group_size
    sketch = NystromSketch.create(weight.size(1), rank, seed, "cpu")
    sketch.update(x)
    h = sketch.finish(len(x))
    metric = h.diagonal.double().diag() + h.factor.double() @ h.factor.double().T
    metric.diagonal().add_(damping * metric.diagonal().mean())
    group = torch.arange(len(metric)) // size
    old = baseline.scales.double()
    codes = (baseline.dequantize() / old[:, group]).round()
    expected = old.clone()
    for i, w in enumerate(weight.double()):
        b = torch.zeros(len(metric), old.size(1), dtype=torch.double)
        b[torch.arange(len(metric)), group] = codes[i]
        active = b.abs().sum(0) > 0
        a = b[:, active]
        fit = torch.linalg.solve(a.T @ metric @ a, a.T @ metric @ w)
        start = old[i, active]
        test = torch.clamp(fit, 0.8 * start, 1.2 * start).float().double()
        initial = w - a @ start
        residual = w - a @ test
        if residual @ metric @ residual < initial @ metric @ initial:
            expected[i, active] = test
    return expected.float()


@pytest.mark.parametrize("size,order", [(11, True), (3, False), (128, False)])
def test_refit_matches_dense_objective(size, order):
    rng = torch.Generator().manual_seed(71)
    w = torch.randn(67, 7, generator=rng).T
    w[0, :size] = 0
    x = torch.randn(94, 67, generator=rng)
    original = w.clone()
    args = dict(rank=6, group_size=size, block_size=13, act_order=order, seed=45)
    before = quantize(w, x, **args)
    # The generator can be consumed exactly once, even with refitting enabled.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        after = quantize(w, iter([x]), **args, refit_scales=True)
    assert not after.used_rtn
    assert torch.equal(w, original)
    assert torch.equal(after.packed, before.packed)
    assert not torch.equal(after.scales, before.scales)
    assert after.scales[0, 0] == before.scales[0, 0]
    expected = dense_scales(w, before, x, 6, 45, 0.01)
    torch.testing.assert_close(after.scales, expected, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("width,empty", [(9, False), (33, True)])
def test_refit_skips_dense_and_rtn(width, empty):
    w = torch.eye(width)
    inputs = [] if empty else w
    before = quantize(w, inputs, rank=4)
    after = quantize(w, inputs, rank=4, refit_scales=True)
    assert after.used_rtn == before.used_rtn == empty
    assert torch.equal(after.packed, before.packed)
    assert torch.equal(after.scales, before.scales)


def test_clipping_can_spoil_a_joint_update():
    # The first residual cancels along U. Clipping the two coordinates
    # independently breaks cancellation, so only the second row should change.
    weights = torch.tensor([[1.7, 0.65], [1.1, 1.1]])
    codes = torch.ones(2, 2, dtype=torch.int8)
    scales = torch.ones_like(weights)
    d = torch.full((2,), 0.001)
    u = torch.tensor([[1.0], [2.0]])
    refit_scales_(weights, codes, scales, d, u, 1, 0.0)
    torch.testing.assert_close(scales[0], torch.ones(2))
    torch.testing.assert_close(scales[1], weights[1], rtol=2e-4, atol=1e-5)
    assert codes.eq(1).all()


def test_bf16_weight_rounding_can_reverse_a_gain():
    w = torch.tensor([[0.051, 0.332]], dtype=torch.bfloat16)
    codes = torch.tensor([[1, 3]], dtype=torch.int8)
    initial = torch.tensor([[0.1]], dtype=w.dtype)
    d, u = torch.ones(2), torch.ones(2, 1)
    proposed = initial.clone()
    refit_scales_(w.float(), codes, proposed, d, u, 2, 0)

    def loss(scale):
        e = w.float() - codes * scale
        return e.square().sum() + e.sum().square()

    assert loss(proposed.float()) < loss(initial.float())
    assert loss(proposed) > loss(initial)
    actual = initial.clone()
    refit_scales_(w, codes, actual, d, u, 2, 0)
    assert torch.equal(actual, initial)


def test_refit_rejects_explicit_dense_and_invalid_switch():
    w = torch.eye(9)
    with pytest.raises(ValueError, match="refit_scales"):
        quantize(w, w, rank=None, refit_scales=True)
    with pytest.raises(ValueError, match="refit_scales"):
        quantize(w, w, refit_scales="no")


def test_undamped_woodbury_keeps_only_unsupported_rows():
    # A zero diagonal prevents division in the first row. In the second
    # it belongs to an empty code group, so the other groups can still fit.
    codes = torch.tensor([[1, 1, 1], [0, 1, 1]], dtype=torch.int8)
    scales = torch.ones(2, 3)
    d = torch.tensor([0.0, 1.0, 1.0])
    u = torch.ones(3, 1)
    refit_scales_(1.1 * codes, codes, scales, d, u, 1, 0)
    torch.testing.assert_close(scales, torch.tensor([[1, 1, 1], [1, 1.1, 1.1]]))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_stored_scales_across_row_tiles(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = torch.Generator(device=device).manual_seed(789)
    codes = torch.randint(-8, 8, (257, 67), generator=rng, device=device).to(torch.int8)
    codes[:, ::10] = 1
    values = codes.float()
    weights = 1.1 * values
    scales = torch.ones(257, 7, dtype=torch.bfloat16, device=device)
    d = torch.ones(67, device=device)
    u = torch.randn(67, 4, generator=rng, device=device) * 0.1
    refit_scales_(weights, values, scales, d, u, 10, 0.01)
    groups = torch.arange(67, device=device) // 10
    assert torch.equal(values, codes * scales.float()[:, groups])
    assert torch.equal(scales, torch.full_like(scales, 1.1))
