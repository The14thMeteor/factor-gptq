# LLM Compressor integration

The patch adds Factor GPTQ to `GPTQModifier`. Dense GPTQ remains the
default. LLM Compressor handles calibration, weight observers, rounding
kernels and `compressed-tensors` export. The patch is self-contained.
The example and benchmarks below also use the local `factor-gptq` package.

## Installation

Run the commands from the `factor-gptq` repository root. They create a
patch file and a sibling checkout at the [tested revision](https://github.com/vllm-project/llm-compressor/commit/6bb3b356bc3e71237e5aa63653a4122aba69d22d).

```sh
python integrations/llmcompressor/export.py runs/factor.patch
git clone https://github.com/vllm-project/llm-compressor.git ../llm-compressor
git -C ../llm-compressor switch -c codex/factor-gptq 6bb3b356bc3e71237e5aa63653a4122aba69d22d
git -C ../llm-compressor apply --check ../factor-gptq/runs/factor.patch
git -C ../llm-compressor apply ../factor-gptq/runs/factor.patch
```

For the [tested dependencies](constraints.txt), start with a separate
Python 3.12 environment and a CUDA build of PyTorch 2.12.1. Set
`BUILD_TYPE` to `release` so the build uses the released version of
`compressed-tensors`.

| Shell | Command |
| --- | --- |
| Bash | `export BUILD_TYPE=release` |
| PowerShell | `$env:BUILD_TYPE="release"` |

On Windows, also run `python -m pip install triton-windows==3.7.1.post27`.

```sh
python -m pip install -c integrations/llmcompressor/constraints.txt -e . -e ../llm-compressor pytest pytest-mock pytest-rerunfailures
```

## Quantize a model

[compress.py](../../examples/compress.py) reads a local checkpoint and a
UTF-8 file with one calibration example per line. It uses up to 32 nonempty
lines, truncating each to 256 tokens. Use a BF16-capable CUDA GPU and a
new output directory for each run.

```sh
python examples/compress.py ./Qwen3-4B ./calibration.txt --low-vram --out runs/qwen-wide
python examples/compress.py ./Qwen3-4B ./calibration.txt --low-vram --dense --out runs/qwen-dense
```

`--low-vram` keeps inactive weights in CPU memory. LLM Compressor stages
the next subgraph in pinned memory and runs it on CUDA. The
[export helper](../../src/factor_gptq/llmcompressor.py) separates the
output head from the last decoder block when possible, then removes the
offload hooks so embedding comparison and saving run on CPU.

Omit `--low-vram` to keep the model on the GPU. Both modes cache
intermediate activations on CPU. Use `--dense` to disable the Hessian
approximation independently of weight placement.

### Limiting the CUDA allocator

If PyTorch reserves more memory than you can spare, use
`--allocator-limit-mib` to cap the process's CUDA allocator. For example,
the following command gives PyTorch up to 4 GiB.

```sh
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --low-vram --allocator-limit-mib 4096 --out runs/qwen7b
```

The CUDA context and other allocations can take the process above this
limit. A lower cap can cause an out-of-memory error. On an RTX 5090
under Windows, a 3 GiB cap worked for fixed-length calibration windows.
With [variable-length inputs](../../docs/results.md#dedicated-gpu-memory-on-windows),
the same cap required the [writeback patch](#optional-writeback-patch).
By default, the script leaves the allocator unchanged.

### Module batching

LLM Compressor decides which modules to quantize together based on
free GPU memory. This can change the rounded weights even with the same
seed and input. To quantize one module at a time, pass
`--one-module-at-a-time` to `examples/compress.py` or set
`batched_quantization=1` in `GPTQModifier`.

On a [10 GB RTX 3080](../../docs/results.md#variable-length-calibration),
this setting gave identical exports with 3,070 and 4,094 MiB free.
It leaves the calibration samples, GPTQ block size and weight group
size unchanged. Results can still vary across GPU architectures.

### Optional writeback patch

To reproduce the [combined memory measurements](../../docs/results.md#writeback-optimization),
apply [PR #3704](https://github.com/vllm-project/llm-compressor/pull/3704)
on top of the factor patch. The commands below use the tested commit.

```sh
git -C ../llm-compressor fetch origin refs/pull/3704/head
git -C ../llm-compressor diff 6bb3b35 38e2bdc6096f5948ed839f1f31e98642645cbad1 --output=../factor-gptq/runs/writeback.patch
git -C ../llm-compressor apply --check ../factor-gptq/runs/writeback.patch
git -C ../llm-compressor apply ../factor-gptq/runs/writeback.patch
```

Run the same export commands with new output directories. Both methods
now release temporary buffers earlier.

## Recipe options

For an existing `oneshot` call, pass the following modifier as `recipe`.

```python
from llmcompressor.modifiers.gptq import GPTQModifier

recipe = GPTQModifier(
    targets="Linear",
    ignore=["lm_head"],
    scheme="W4A16",
    hessian_rank=128,
    hessian_min_width=9728,
    hessian_seed=20261127,
)
```

| Option | Default | Meaning |
| --- | ---: | --- |
| `hessian_rank` | `None` | A positive integer enables the Nyström approximation. |
| `hessian_min_width` | `1` | Minimum number of input features for an eligible layer. |
| `hessian_seed` | `0` | Seed for the local generator that draws the projection. |

With a rank set, calibration requires a single process and `torch.nn.Linear`
targets. Layers with `in_features <= 2 * hessian_rank + 1` always use dense
GPTQ. Omit the three options to run the dense baseline.

The script defaults to the model's `intermediate_size` for the width
cutoff. On Qwen3-4B, 9,728 selects the MLP `down_proj` layers. For other
architectures, check the input widths or pass `--min-width`. The
[benchmark](../../benchmarks/README.md) checks the selected layers and
evaluates the reloaded model.

## Tests

From the `factor-gptq` root, run the two test modules added by the patch.

```sh
python -m pytest -q ../llm-compressor/tests/llmcompressor/modifiers/gptq/test_factor_kernels.py ../llm-compressor/tests/llmcompressor/modifiers/gptq/test_factor_statistics.py
```

For the full GPTQ suite, run `python -m pytest -q -rs tests/llmcompressor/modifiers/gptq`
from the LLM Compressor checkout. Some tests need Hub fixtures, two CUDA
devices or an Intel XPU. The [reported runs](../../docs/results.md) used
local fixtures and `USE_HUB_KERNELS=NO`.

## Patch contents

[export.py](export.py) combines [adapter.patch](adapter.patch), the
[solver](../../src/factor_gptq/factor.py) and the [tests](tests) into a
UTF-8 patch with LF line endings. It requires a new output file.

To update the adapter, edit the upstream checkout and save the diff with
`git diff --output`. Exclude `factor.py` and the two `test_factor_*.py`
modules, which the exporter adds directly. The [review notes](review.md)
describe the changes and their interaction with [writeback PR #3704](https://github.com/vllm-project/llm-compressor/pull/3704).
