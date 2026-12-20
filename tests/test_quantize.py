"""Use an independent, column-at-a-time dense oracle for the same matrix."""

from dataclasses import asdict

import pytest
import torch

from factor_gptq import QuantizedWeight, quantize
from factor_gptq.factor import NystromSketch, effective_rank


def dense_oracle(w, h, size, order, damping):
    """No blocks, low-rank updates, packing or production rounding code."""
    h = h.double()
    perm = h.diag().argsort(descending=True) if order else torch.arange(len(h))
    h = h[perm][:, perm]
    h.diagonal().add_(damping * h.diag().mean())
    r = torch.linalg.cholesky(torch.linalg.inv(h), upper=True)
    work = w[:, perm].double()
    result = torch.empty_like(w)
    for i, col in enumerate(perm.tolist()):
        start = col // size * size
        scale = w[:, start : start + size].abs().amax(dim=1) / 7
        q = (work[:, i] / scale).round().clamp(-8, 7) * scale
        result[:, col] = q
        error = (work[:, i] - q) / r[i, i]
        work[:, i:] -= error[:, None] * r[i, i:]
    return result


@pytest.mark.parametrize(
    "rank,block,order",
    [(7, 7, True), (5, 16, False), (None, 9, True), (None, 16, False)],
)
def test_matches_materialized_hessian(rank, block, order):
    rng = torch.Generator().manual_seed(57)
    w = torch.randn(9, 67, generator=rng)
    x = torch.randn(114, 67, generator=rng)
    w0, x0 = w.clone(), x.clone()
    if rank is None:
        h = (2 / len(x)) * (x.T @ x)
    else:
        sketch = NystromSketch.create(67, rank, 41, "cpu")
        sketch.update(x)
        f = sketch.finish(len(x))
        h = f.diagonal.diag() + f.factor @ f.factor.T
        torch.testing.assert_close(h.diag(), 2 * x.square().mean(0))
    expected = dense_oracle(w, h, 11, order, 0.01)
    actual = quantize(
        w, x, rank=rank, block_size=block, group_size=11, seed=41, act_order=order
    )
    assert not actual.used_rtn
    torch.testing.assert_close(actual.dequantize(), expected)
    assert torch.equal(w, w0) and torch.equal(x, x0)


def test_one_pass_autocast_and_serialization(tmp_path):
    rng = torch.Generator().manual_seed(200)
    w = torch.randn(33, 4, generator=rng).T.bfloat16().requires_grad_(True)
    x = torch.randn(3, 16, 33, generator=rng).bfloat16()
    before = torch.random.get_rng_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = quantize(w, (batch for batch in x), rank=4, block_size=7, group_size=8)
    assert torch.equal(torch.random.get_rng_state(), before)
    reference = quantize(w, x, rank=4, block_size=7, group_size=8)
    assert torch.equal(result.packed, reference.packed)
    assert result.packed.dtype == torch.uint8 and result.packed.shape == (4, 17)
    assert not (result.packed[:, -1] >> 4).any()
    assert result.scales.shape == (4, 5) and not result.scales.requires_grad
    path = tmp_path / "w.pt"
    torch.save(asdict(result), path)
    restored = QuantizedWeight(**torch.load(path, weights_only=True))
    assert torch.equal(restored.dequantize(w.dtype), result.dequantize(w.dtype))


@pytest.mark.parametrize("rank", [None, 2])
def test_dead_inputs_and_rtn(rank):
    w = torch.tensor([[7.0, -7.0, 0, 0, 0.1, -1.8, 1.9, -0.1, 0, 0]])
    empty = quantize(w, [], rank=rank)
    assert empty.used_rtn
    assert empty.packed.tolist() == [[0x97, 0, 0xE0, 2, 0]]
    assert torch.equal(empty.dequantize(), w.round())
    dead = torch.eye(10)
    dead[:, 0] = 0
    result = quantize(w, dead, rank=rank)
    assert not result.used_rtn
    assert result.dequantize()[0, 0] == 0
    assert torch.isfinite(result.dequantize()).all()


def test_narrow_layers_stay_dense():
    assert effective_rank(9, 4) is None and effective_rank(10, 4) == 4
    w = torch.eye(9)
    assert torch.equal(quantize(w, w).packed, quantize(w, w, rank=None).packed)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_quantize_correlated_inputs(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = torch.Generator(device=device).manual_seed(5)
    basis = torch.randn(4, 65, device=device, generator=rng)
    x = torch.randn(128, 4, device=device, generator=rng) @ basis
    w = torch.randn(32, 65, device=device, generator=rng)
    q = quantize(w, x, rank=8, block_size=8, group_size=32)
    assert not q.used_rtn and q.packed.device == w.device
    assert torch.isfinite(q.dequantize()).all()
    assert ((q.dequantize() - w) @ x.T).norm() < (w @ x.T).norm() * 0.1


@pytest.mark.parametrize(
    "args",
    [
        {"rank": 0},
        {"rank": True},
        {"group_size": -1},
        {"block_size": 0},
        {"damping": float("nan")},
        {"damping": -0.1},
        {"seed": 2**64},
    ],
)
def test_reject_invalid_options(args):
    with pytest.raises(ValueError):
        quantize(torch.ones(1, 8), torch.eye(8), **args)


def test_bad_inputs():
    w = torch.ones(4, 13)
    with pytest.raises(ValueError, match="last dimension"):
        quantize(w, torch.rand(3, 12))
    for rank in (None, 2):
        with pytest.raises(ValueError, match="non-finite"):
            quantize(w, w * torch.nan, rank=rank)
    for value in (torch.inf, torch.nan):
        invalid = w.clone()
        invalid[0, -1] = value
        with pytest.raises(ValueError, match="non-finite weights"):
            quantize(invalid, w, group_size=8)
