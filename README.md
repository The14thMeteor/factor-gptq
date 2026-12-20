# Factor GPTQ

[简体中文](README.zh-CN.md) · [Algorithm](docs/algorithm.md) · [Usage](docs/usage.md) · [Reproducing the benchmarks](benchmarks/README.md)

Factor GPTQ quantizes `torch.nn.Linear` weights to INT4. To save memory
during calibration, it combines a low-rank Nyström approximation of the
layer Hessian with a correction that preserves its diagonal.

Each `down_proj` layer in Qwen3-4B has 9,728 input features. With `rank=128`,
the FP32 calibration statistics take 9.54 MiB per layer, down from 361 MiB
for the full Hessian.

## Quick start

Run the CPU example from the repository root with Python 3.10+ and PyTorch 2.5+.

```sh
python -m pip install .
python examples/linear.py
```

```python
import torch
from factor_gptq import quantize

torch.manual_seed(7)
layer = torch.nn.Linear(512, 64, bias=False)
x = torch.randn(1024, 512)
q = quantize(layer.weight, x, rank=32)

print(q.packed.shape)  # torch.Size([64, 256]), two weights per byte
weight = q.dequantize(layer.weight.dtype)
```

Replace `x` with the layer's input activations from your calibration set.
Pass a tensor of shape `[..., in_features]` or an iterable of batches.
`quantize` leaves the original weights unchanged.

Set `rank=None` to use the full Hessian. Layers with `in_features <= 2 * rank + 1`
use it automatically.

## LLM Compressor integration

After [installing the integration](integrations/llmcompressor/README.md),
pass a local checkpoint and a text file with one calibration example per
line to [compress.py](examples/compress.py).

```sh
python examples/compress.py ./Qwen3-4B ./calibration.txt --low-vram --out runs/qwen
```

`--low-vram` keeps inactive weights in system memory and exports the
`compressed-tensors` checkpoint from CPU. Omit it to keep the model on
GPU. The example uses Factor GPTQ for wide linear layers in a single
process. Add `--dense` for LLM Compressor's default GPTQ.

## Benchmarks

We quantized Qwen3-4B-Instruct-2507 with LLM Compressor on an RTX 5090
(W4A16, group size 128). Of the 252 linear layers quantized, only the 36
`down_proj` layers used the approximation (`rank=128`).

| Peak GPU memory during conversion | Dense GPTQ | Factor GPTQ |
| --- | ---: | ---: |
| Weights on GPU | 9,502.6 MiB | 8,452.5 MiB |
| CPU offload (`--low-vram`) | 1,968.6 MiB | 918.6 MiB |

With CPU offload, Factor GPTQ used 53% less peak GPU memory than dense
GPTQ. The table shows memory allocated by PyTorch. For the 918.6 MiB
run, the allocator reserved up to 2,080 MiB and the process used about
12 GiB of host memory. See [timings and memory measurements](docs/results.md).

The [perplexity test](docs/results.md) requires the one-sided 95% upper
confidence bound on the relative increase over dense GPTQ to stay at or
below 1%. Qwen3-4B, Qwen2.5-0.5B and SmolLM2-1.7B passed on both
evaluation sets. Pythia-160m failed on both.

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/linear.py --device cpu   # Benchmark one layer
python benchmarks/replay.py                # Recompute results for all four models
python benchmarks/replay.py --low-vram     # Compare GPU placement with CPU offload
python benchmarks/replay.py --historical   # Earlier five-GPU runs with writeback optimization
```
