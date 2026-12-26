# Factor GPTQ

[简体中文](README.zh-CN.md) · [Algorithm](docs/algorithm.md) · [Python API](docs/usage.md) · [LLM Compressor integration](integrations/llmcompressor/README.md) · [Benchmarks](docs/results.md)

Factor GPTQ is a PyTorch library for INT4 weight quantization. For wide
linear layers, it uses a [Nyström approximation with diagonal correction](docs/algorithm.md)
to avoid storing the full Hessian.

When quantizing Qwen2.5-7B on an RTX 5090, Factor GPTQ reduced
[peak GPU memory use](#benchmarks) by **4.44 GiB** compared with dense GPTQ.

## Installation

Factor GPTQ requires Python 3.10+ and PyTorch 2.5+. Install it from the
repository root.

```sh
python -m pip install .
```

## Quantize a linear layer

`quantize` returns a `QuantizedWeight` object and leaves the original
weights unchanged. This example runs on CPU.

```python
import torch
from factor_gptq import quantize

torch.manual_seed(7)
layer = torch.nn.Linear(512, 64, bias=False)
x = torch.randn(1024, 512)
q = quantize(layer.weight, x, rank=32)

# Each byte stores two INT4 weights.
print(q.packed.shape)  # torch.Size([64, 256])
weight = q.dequantize(layer.weight.dtype)
```

- `x` holds the layer's input activations as a tensor or an
  [iterable of batches](examples/linear.py). `quantize` reads the data once.
- `rank` sets the dimension of the random projection (default `128`).
  The solver uses dense GPTQ if `rank=None` or `in_features <= 2 * rank + 1`.

Each MLP down projection (`down_proj`) in Qwen2.5-7B has 18,944 input
features. The FP32 calibration statistics occupy 1,369 MiB per layer
with dense GPTQ and **18.57 MiB** with Factor GPTQ at `rank=128`.

## Quantize a model

The [export script](examples/compress.py) requires a CUDA GPU with BF16
support and the [Factor GPTQ patch for LLM Compressor](integrations/llmcompressor/README.md).
The integration currently supports single-process calibration only.

Pass a local model directory and a UTF-8 file with one calibration example
per line. The script uses the first 32 nonempty lines and limits each example
to 256 tokens. The `--out` directory must not already exist.

```sh
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --low-vram --out runs/qwen
```

The script applies W4A16 quantization (4-bit weights, 16-bit activations)
to all `torch.nn.Linear` layers except the output head. Factor GPTQ and dense
GPTQ both export `compressed-tensors` checkpoints.

| Option | Description |
| --- | --- |
| `--low-vram` | Transfer weights to the GPU as needed and export the model on the CPU. By default, weights stay on the GPU. |
| `--dense` | Use dense GPTQ with the full Hessian. |
| `--one-module-at-a-time` | Quantize one layer at a time to keep [batch boundaries](docs/results.md#variable-length-calibration) independent of available GPU memory. |
| `--refit-scales` | Refit group scales while keeping the current layer's INT4 codes fixed. Disabled by default. In Python, set [`refit_scales=True`](docs/usage.md#refitting-group-scales). |

## Benchmarks

### GPU memory and quantization time

Both methods used W4A16 with groups of 128 weights on a single RTX 5090.
Factor GPTQ used `rank=128` for the MLP down projections and dense GPTQ
for the other quantized layers.

The table shows peak GPU memory allocated by PyTorch from model loading
through export. It excludes the CUDA context and unused memory held by
the allocator.

| Model | Weights | Dense GPTQ | Factor GPTQ |
| --- | --- | ---: | ---: |
| Qwen2.5-7B | CPU offload | 6,752.5 MiB | 2,206.2 MiB |
| Qwen2.5-7B | GPU resident | 20,879.8 MiB | 16,334.0 MiB |
| Qwen3-4B-Instruct-2507 | CPU offload | 1,968.6 MiB | 918.6 MiB |
| Qwen3-4B-Instruct-2507 | GPU resident | 9,502.6 MiB | 8,452.5 MiB |

With CPU offload, calibration and quantization of Qwen2.5-7B took
56.18 s with dense GPTQ and 38.93 s with Factor GPTQ (medians of three
runs after warmup). Factor GPTQ used up to 19.61 GiB of host memory.

On a [10 GB RTX 3080](docs/results.md#rtx-3080), we reserved GPU memory
in a separate process, leaving **3,070 MiB free** at startup. With CPU
offload, Factor GPTQ quantized and exported Qwen2.5-7B. We then reloaded
the checkpoint and scored all 120 evaluation windows.

### Perplexity and last-word prediction

The [WikiText-2 evaluation](docs/results.md#perplexity) uses dense GPTQ
as the baseline. On each of two evaluation sets, the one-sided 95% upper
confidence bound on the relative increase in perplexity must be at most 1%.

Four of five models met this criterion on both sets. For
[Pythia-160m](docs/results.md#pythia-160m), perplexity increased by
0.67% and 1.17%, with upper bounds of 2.54% and 2.28%, respectively.

On Qwen2.5-7B, [refitting group scales](docs/results.md#scale-refitting)
reduced perplexity on both WikiText-2 sets. Last-word prediction
accuracy on the LAMBADA validation set fell by 0.37 percentage points
(18 fewer correct predictions out of 4,858). The paired 95% bootstrap
confidence interval was −1.09 to +0.33 percentage points.

## Reproduce the results

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/replay.py --low-vram
```

`replay.py` recomputes the statistics on CPU from the saved measurements.
See the [benchmark guide](benchmarks/README.md) to rerun quantization and
evaluation. If GPU memory is limited, use [CPU offload for scoring](benchmarks/README.md#scoring-with-cpu-offload)
or pass `--factor-only` to `benchmarks/model.py` to skip the dense baseline.

## License

The original code is available under the [MIT License](LICENSE).
LLM Compressor code, models and datasets retain their
[respective licenses](docs/provenance.md#licensing).
