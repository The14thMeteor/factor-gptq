# Factor GPTQ

[简体中文](README.zh-CN.md) · [Algorithm](docs/algorithm.md) · [Usage](docs/usage.md) · [Reproducing the benchmarks](benchmarks/README.md)

Factor GPTQ quantizes `torch.nn.Linear` weights to INT4. To save memory
during calibration, it combines a low-rank Nyström approximation of the
layer Hessian with a correction that preserves its diagonal.

Each `down_proj` layer in Qwen2.5-7B has 18,944 input features. With `rank=128`,
the FP32 calibration statistics take 18.57 MiB per layer, down from 1,369 MiB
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
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --low-vram --out runs/qwen
```

By default, the model stays on GPU. `--low-vram` keeps inactive weights
in system memory and exports the `compressed-tensors` checkpoint from
CPU. The example uses Factor GPTQ for wide linear layers in a single
process. Add `--dense` for LLM Compressor's default GPTQ.

To let LLM Compressor handle export, replace `--low-vram` with
`--standard-offload` or [call `oneshot` directly](integrations/llmcompressor/README.md#recipe-options).
Two optional patches keep the unused output projection on CPU during
calibration and compare embeddings there before saving. With Factor GPTQ
on Qwen2.5-7B, [peak allocation](docs/results.md#factor-gptq-with-the-standard-pipeline) fell
from 3,240.7 to 2,206.2 MiB. The `--low-vram` example already reaches
2,206.2 MiB. The [calibration patch](integrations/llmcompressor/README.md#keep-the-output-projection-on-cpu)
reduces its peak reserved memory from 4,174 to 3,134 MiB.

## Benchmarks

We used LLM Compressor on one RTX 5090 with W4A16 and a group size of 128.
Only the MLP output projections used the approximation (`rank=128`).
The table shows peak GPU memory allocated by PyTorch from loading through
export. The CPU offload rows use `--low-vram` without the optional patches.

| Model | Weight placement | Dense GPTQ | Factor GPTQ |
| --- | --- | ---: | ---: |
| Qwen2.5-7B | CPU offload | 6,752.5 MiB | 2,206.2 MiB |
| Qwen2.5-7B | GPU resident | 20,879.8 MiB | 16,334.0 MiB |
| Qwen3-4B-Instruct-2507 | CPU offload | 1,968.6 MiB | 918.6 MiB |
| Qwen3-4B-Instruct-2507 | GPU resident | 9,502.6 MiB | 8,452.5 MiB |

On Qwen2.5-7B, Factor GPTQ saved **4.44 GiB** in both modes. That reduced
peak allocation by 22% with weights on GPU and by 67% with CPU offload.

With CPU offload, calibration and quantization took 56.18 s for dense
GPTQ and 38.93 s for Factor GPTQ. Keeping weights on GPU reduced the
Factor GPTQ time to 32.11 s. Times are medians of three warm runs.

On Qwen2.5-7B, Factor GPTQ with CPU offload used up to 19.61 GiB of host memory.
The GPU also needs space for the allocator cache and the CUDA context.
In a [separate Windows run](docs/results.md#dedicated-gpu-memory-on-windows),
the highest sampled dedicated GPU memory use was 9,087 MiB for dense GPTQ
and 4,837 MiB for Factor GPTQ. An [optional allocator limit](integrations/llmcompressor/README.md#limiting-the-cuda-allocator)
can reduce the peak further.

For perplexity evaluation, `benchmarks/model.py` loads the entire model
on the GPU by default. With [`--offload-eval`](benchmarks/README.md#scoring-with-cpu-offload),
it loads one block at a time. On the same 7B Factor GPTQ checkpoint, peak
allocation during scoring fell from 15.81 GiB to 1.43 GiB. Scoring time
increased from 14.16 s to 34.39 s.

On a [10 GB RTX 3080](docs/results.md#rtx-3080), calibration and quantization
took 94.26 s for dense GPTQ and 40.95 s for Factor GPTQ with CPU offload.
With a second process leaving only **3,070 MiB free**, Factor GPTQ
quantized Qwen2.5-7B, exported it, reloaded it and scored all 120 windows.
The scoring process used up to 19.85 GiB of host memory.

With 32 calibration windows of 256 tokens, the files and per-token losses
matched the unrestricted run. With [variable-length text](docs/results.md#variable-length-calibration),
automatic batching produced different weights at 3,070 and 4,094 MiB.
Quantizing one module at a time gave identical files at both budgets.
Use `--one-module-at-a-time` in `examples/compress.py` for this setting.

Use `--factor-only` to skip the dense baseline on smaller GPUs.

```sh
python benchmarks/model.py qwen25-7b --download --low-vram --offload-eval --factor-only --out runs/qwen7b-factor
```

The [perplexity test](docs/results.md#perplexity) requires the one-sided 95% upper
confidence bound on the relative increase over dense GPTQ to stay at or
below 1%. Qwen2.5-7B, Qwen3-4B, Qwen2.5-0.5B and SmolLM2-1.7B passed on both
evaluation sets. Pythia-160m failed on both.

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/linear.py --device cpu   # Benchmark one layer
python benchmarks/replay.py                # Recompute the original four-model results
python benchmarks/replay.py --low-vram     # Compare weight placement on five models
python benchmarks/replay.py --historical   # Earlier five-GPU runs with writeback optimization
```
