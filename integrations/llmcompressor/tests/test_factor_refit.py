"""Scale fitting must precede propagation and keep the selected INT4 codes."""

import pytest
import torch
from compressed_tensors.compressors.pack_quantized import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from compressed_tensors.quantization.lifecycle.initialize import (
    initialize_module_for_quantization,
)

from llmcompressor.core import State
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization.calibration import (
    initialize_observer,
    observe,
)


def test_refit_requires_factored_int4_groups():
    with pytest.raises(ValueError, match="requires hessian_rank"):
        GPTQModifier(refit_scales=True).on_initialize(State())
    model = torch.nn.Sequential(torch.nn.Linear(256, 8))
    state = State(model=model)
    modifier = GPTQModifier(scheme="W8A8", refit_scales=True, hessian_rank=8)
    modifier.initialize(state)
    with pytest.raises(ValueError, match="symmetric grouped INT4"):
        modifier.on_calibration_start(state, None)


@torch.no_grad()
def compress(enabled, device, order):
    rng = torch.Generator().manual_seed(89)
    args = QuantizationArgs(num_bits=4, strategy="group", group_size=32, actorder=order)
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    modifier = GPTQModifier(
        hessian_rank=8,
        hessian_min_width=160,
        block_size=32,
        batched_quantization=2,
        refit_scales=enabled,
    )
    layers = []
    # One valid and one zero-input module in the same batch, then a dense layer.
    for i, width in enumerate((160, 160, 128)):
        layer = torch.nn.Linear(
            width, 12, bias=False, dtype=torch.bfloat16, device=device
        )
        layer.weight.copy_(torch.randn(12, width, generator=rng))
        layer.quantization_scheme = scheme
        initialize_module_for_quantization(layer)
        initialize_observer(layer, "weight")
        observe(layer, "weight")
        modifier._module_names[layer] = str(i)
        x = torch.randn(96, width, generator=rng).to(device)
        modifier.calibrate_module(layer, (x if i != 1 else x * 0,), None)
        layers.append(layer)
    with torch.autocast(device, dtype=torch.bfloat16):
        modifier.compress_modules()
    assert not modifier._hessians and not modifier._num_tokens
    assert modifier._rtn_fallback_module_names == ["1"]
    result = []
    for layer in layers:
        state = {
            k: v.cpu() for k, v in layer.state_dict().items() if k.startswith("weight")
        }
        raw = PackedQuantizationCompressor.compress(state, scheme)
        restored = PackedQuantizationCompressor.decompress(raw.copy(), scheme)
        assert torch.equal(restored["weight"], layer.weight.cpu())
        result.append((raw["weight_packed"], raw["weight_scale"]))
    return result


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("order", ["weight", None])
def test_refit_preserves_packed_codes_and_skips_fallbacks(device, order):
    if device == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        pytest.skip("Requires BF16 CUDA")
    before, after = [compress(flag, device, order) for flag in (False, True)]
    for i, ((p, s), (q, t)) in enumerate(zip(before, after)):
        assert torch.equal(p, q)
        assert torch.equal(s, t) == (i != 0)
        assert (t > 0).all() and torch.isfinite(t).all()
