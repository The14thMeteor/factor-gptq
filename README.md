# Factor GPTQ

[简体中文](README.zh-CN.md) · [Algorithm](docs/algorithm.md) · [Python API](docs/usage.md) · [Benchmarks](docs/results.md)

Factor GPTQ quantizes wide linear layers to INT4 with less GPU memory.
It builds a [Nyström approximation](docs/algorithm.md) of the layer
Hessian from a random projection and restores the original diagonal.
GPTQ can then update the weights without forming the full Hessian or
its inverse.

For one Qwen2.5-7B `down_proj` layer, the full FP32 Hessian takes
1,369 MiB. At rank 128 the calibration statistics take **18.57 MiB**.
The savings apply during quantization. The exported W4A16 model uses
the same storage format as dense GPTQ.

## Quantize a linear layer

Install from the repository root with Python 3.10+ and PyTorch 2.5+.
The [example](examples/linear.py) runs on CPU.

```sh
python -m pip install .
```

```python
import torch
from factor_gptq import quantize

torch.manual_seed(7)
layer = torch.nn.Linear(512, 64, bias=False)
x = torch.randn(1024, 512)
q = quantize(layer.weight, x, rank=32)

print(q.packed.shape)  # torch.Size([64, 256]), two INT4 weights per byte
weight = q.dequantize(layer.weight.dtype)
```

For a trained model, pass the layer's input activations as `x`. A tensor
or an iterable of batches works. `quantize` reads the inputs once and
leaves the original weights untouched. `rank=None` selects dense GPTQ.
The solver also uses dense GPTQ when `in_features <= 2 * rank + 1`.

## Quantize a model

[Install the LLM Compressor patch](integrations/llmcompressor/README.md).
The [export script](examples/compress.py) takes a local checkpoint and
a text file with one calibration example per line.

```sh
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --low-vram --out runs/qwen
```

`--low-vram` keeps inactive weights on CPU and saves the `compressed-tensors`
checkpoint there. Omit it to keep the weights on GPU. Use `--dense` for
a comparison with standard GPTQ. The patch supports single-process
calibration of `torch.nn.Linear` layers.

[Scale refitting](docs/results.md#scale-refitting) is optional. Enable it
with `--refit-scales` or `refit_scales=True`. It adjusts the group scales
after rounding and keeps the layer's INT4 codes fixed. On Qwen2.5-7B it
lowered perplexity on both WikiText-2 sets, but the model answered 18
fewer LAMBADA items correctly out of 4,858. The 95% confidence interval
for the accuracy change includes zero.

## Benchmarks

We measured peak GPU memory allocated by PyTorch from loading through
export on one RTX 5090. Both methods used W4A16 with groups of 128.
Only the MLP down projections used the rank-128 approximation.

| Model | Weights | Dense GPTQ | Factor GPTQ |
| --- | --- | ---: | ---: |
| Qwen2.5-7B | CPU offload | 6,752.5 MiB | 2,206.2 MiB |
| Qwen2.5-7B | GPU resident | 20,879.8 MiB | 16,334.0 MiB |
| Qwen3-4B-Instruct-2507 | CPU offload | 1,968.6 MiB | 918.6 MiB |
| Qwen3-4B-Instruct-2507 | GPU resident | 9,502.6 MiB | 8,452.5 MiB |

On Qwen2.5-7B, peak allocation fell by **4.44 GiB** with either placement.
With CPU offload, calibration and quantization took 38.93 s with Factor
GPTQ and 56.18 s with dense GPTQ (medians of three warm runs). Factor
GPTQ used up to 19.61 GiB of host memory.

The CUDA context and allocator cache also take up GPU memory. On a
[10 GB RTX 3080](docs/results.md#rtx-3080) with **3,070 MiB free**,
we quantized, saved and reloaded Qwen2.5-7B and scored all 120 windows
using CPU offload. For [variable-length inputs](docs/results.md#variable-length-calibration),
use `--one-module-at-a-time` to keep batching independent of free memory.

Four of five models met the [perplexity criterion](docs/results.md#perplexity)
on both WikiText-2 sets. On [Pythia-160m](docs/results.md#pythia-160m),
perplexity rose by 0.67% and 1.17% relative to dense GPTQ. The one-sided
95% upper bounds were 2.54% and 2.28%. Neither result rules out an
increase larger than 1%.

## Reproduce the results

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/replay.py --low-vram
```

Replay reads the saved results on CPU. The [benchmark guide](benchmarks/README.md)
also covers [scoring with CPU offload](benchmarks/README.md#scoring-with-cpu-offload)
and running Factor GPTQ alone when the dense baseline runs out of memory.

## License

The original code is available under the [MIT License](LICENSE).
LLM Compressor code, models and datasets retain their
[respective licenses](docs/provenance.md#licensing).
