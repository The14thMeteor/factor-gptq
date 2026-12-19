"""Run on CPU, with no downloads. Change device to cuda for a GPU."""

import torch

from factor_gptq import quantize

rng = torch.Generator().manual_seed(7)
weight = torch.randn(64, 512, generator=rng)
calibration = torch.randn(8, 128, 512, generator=rng)
held_out = torch.randn(128, 512, generator=rng)

q = quantize(weight, iter(calibration), rank=32)
restored = q.dequantize()
target = held_out @ weight.T
error = (held_out @ restored.T - target).norm() / target.norm()
print(f"{tuple(q.packed.shape)} packed bytes, {q.scales.numel()} FP32 scales")
print(f"relative output error {error:.4f}, RTN fallback {q.used_rtn}")
