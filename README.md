# Factor GPTQ

[简体中文](README.zh-CN.md) · [Algorithm](docs/algorithm.md) · [Benchmarks](benchmarks/README.md) · [LLM Compressor](integrations/llmcompressor/README.md)

Quantize a PyTorch linear layer to int4 from a stream of activations. For wide
layers, Factor GPTQ replaces the dense input second moment with a Nyström
factor and a diagonal correction. At width 9,728 and rank 128, this shrinks
calibration statistics **from 361 MiB to 9.54 MiB** per layer. Actual peak memory
also depends on weights, activations and the solver.

## Try one layer

Use Python 3.10+ with a suitable PyTorch build. Run these commands from the checkout.

```sh
python -m pip install .
python examples/linear.py
```

```python
import torch
from factor_gptq import quantize

layer = torch.nn.Linear(512, 64, bias=False)
batches = (torch.randn(128, 512) for _ in range(8))
q = quantize(layer.weight, batches, rank=32, seed=7)

print(q.packed.shape)                # [64, 256], uint8
print(q.scales.shape)                # [64, 4], float32
weight = q.dequantize(layer.weight.dtype)
```

- Pass one tensor `[..., in_features]` or an iterable of batches. Select valid
  tokens with `x[attention_mask.bool()]`. Computation uses FP32 on the weight
  device. The input weights and global RNG state are preserved.
- `rank=None` selects dense GPTQ. Widths at most `2 * rank + 1` stay dense
  automatically. Defaults are rank 128, group and block sizes 128, damping
  0.01, activation ordering on and projection seed 0.
- The reference uses a fixed per-row, per-group scale of `absmax / 7`, signed
  codes from −8 to 7, and the low nibble first. `q.used_rtn` flags a fallback
  to nearest rounding. [Storage and edge cases](docs/usage.md).
- For full model export, use the [native LLM Compressor integration](integrations/llmcompressor/README.md).
  It reuses the project's solver, the host observer, block kernels and
  compressed-tensors format. The standalone packed tensor is a reference
  format for one layer.

## Measure before deploying

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/linear.py --device cpu
python benchmarks/replay.py
python benchmarks/replay.py --historical
```

The first replay recomputes the current four-model results. The second
rebuilds the historical five-GPU table and quality checks. Neither requires
a GPU. On Qwen3-4B, the standalone patch reduced peak allocated memory
from **9,502.6 to 8,452.5 MiB** on an RTX 5090. For rank 128 on wide MLP
projections, three of four models met the 1% perplexity criterion. Pythia-160m
missed it on both panels. Applying the approximation to every layer also
missed it on Qwen2.5-0.5B. These are offline conversion experiments. They
do not establish an inference speedup.

[Reproduce a full conversion](benchmarks/README.md) · [Results and limitations](docs/results.md) · [Provenance](docs/provenance.md)
