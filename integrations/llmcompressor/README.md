# LLM Compressor integration

[RFC #3750](https://github.com/vllm-project/llm-compressor/issues/3750)
and [PR #3751](https://github.com/vllm-project/llm-compressor/pull/3751)
propose adding Factor GPTQ to `GPTQModifier`. The solver reuses LLM
Compressor's observers, rounding kernels and `compressed-tensors` export.
Recipes without `hessian_rank` keep using dense GPTQ.

The patch below includes the solver and an optional [scale refit](#refit-group-scales).
The upstream proposal covers only the solver. To reproduce the benchmarks,
apply the patch to the pinned revision below. Skip the patch if you are
testing the PR branch directly.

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

To update an older installation, generate a new patch and apply it to a
clean checkout of the same revision.

The patch works without a separate Factor GPTQ installation. The
[example](../../examples/compress.py) and [benchmarks](../../benchmarks/README.md)
also use the local `factor-gptq` package. Start with a Python 3.12
environment and a CUDA build of PyTorch 2.12.1. See the
[tested versions](constraints.txt). Set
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
lines, truncating each to 256 tokens. Use a CUDA GPU with BF16 support
and a fresh output directory for each run.

```sh
python examples/compress.py ./Qwen3-4B ./calibration.txt --low-vram --out runs/qwen-wide
python examples/compress.py ./Qwen3-4B ./calibration.txt --low-vram --refit-scales --out runs/qwen-refit
python examples/compress.py ./Qwen3-4B ./calibration.txt --low-vram --dense --out runs/qwen-dense
```

`--low-vram` keeps inactive weights in CPU memory. LLM Compressor stages
the next subgraph in pinned memory and runs it on CUDA. The
[export helper](../../src/factor_gptq/llmcompressor.py) separates the
output head from the last decoder block when possible, then removes the
offload hooks so embedding comparison and saving run on CPU.

`--standard-offload` also loads weights from CPU using pinned memory.
It keeps the default subgraphs and lets `oneshot` save the model. Use
the two patches below to avoid copying the output weights to the GPU
during calibration and embedding comparison.

```sh
python examples/compress.py ./Qwen3-4B ./calibration.txt --standard-offload --out runs/qwen-standard
```

Without either option the model stays on GPU. All three modes cache
intermediate activations on CPU. Use `--dense` to disable the Hessian
approximation independently of weight placement.

### Refit group scales

`--refit-scales` uses the current layer's calibration statistics to
[adjust its group scales](../../docs/algorithm.md#refitting-group-scales)
after GPTQ rounds the weights. This keeps the layer's INT4 codes fixed.
Later layers receive different inputs and may round differently. Check
the [perplexity and last-word results](../../docs/results.md#scale-refitting)
before enabling it.

### Keep the output projection on CPU

During calibration LLM Compressor usually skips the final vocabulary
projection. Its weights can still take up GPU memory when the last block
loads. The optional [output-head patch](output-head.patch) leaves them on
CPU until something reads them. It applies to the pinned revision with or
without Factor GPTQ.

```sh
git -C ../llm-compressor apply --check ../factor-gptq/integrations/llmcompressor/output-head.patch
git -C ../llm-compressor apply ../factor-gptq/integrations/llmcompressor/output-head.patch
```

Run the same `--low-vram` command. The patch uses the model's output
embedding accessor, so the module name can vary. It handles ordinary
CPU-offloaded `torch.nn.Linear` heads in a single process. A head targeted
for quantization, registered for restructuring or using forward hooks
loads as usual. Scoring still runs the real output projection.

See the [paired results](../../docs/results.md#output-projection) and
[reproduction steps](../../benchmarks/README.md#output-projection).

### Compare embeddings on CPU during export

Before saving, LLM Compressor compares the input and output embeddings
to see whether they can share storage. The optional
[export patch](embedding-save.patch) compares them on CPU when both
use a single-process CPU cache. It keeps the same equality check and
works independently of the calibration patch.

```sh
git -C ../llm-compressor apply --check ../factor-gptq/integrations/llmcompressor/embedding-save.patch
git -C ../llm-compressor apply ../factor-gptq/integrations/llmcompressor/embedding-save.patch
```

This helps when using `oneshot(output_dir=...)`. In a
[data-free W4A16 run](../../docs/results.md#data-free-quantization)
on Qwen2.5-7B, peak allocation fell from 2,600 to 1,040 MiB. The
`--low-vram` example already moves the model to CPU before saving.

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
With [variable-length text](../../docs/results.md#variable-length-text-on-the-rtx-5090)
and automatic batching, `--low-vram` also needed the
[writeback patch](#optional-writeback-patch). At the same cap,
`--standard-offload` needed the calibration, export and writeback patches.
By default, the script leaves the allocator unchanged.

### Module batching

LLM Compressor decides which modules to quantize together based on
free GPU memory. This can change the rounded weights even with the same
seed and input. To quantize one module at a time, pass
`--one-module-at-a-time` to `examples/compress.py` or set
`batched_quantization=1` in `GPTQModifier`.

The following command finished at 3 GiB on the same text with only
the Factor GPTQ patch. Its weights differed from the automatic run.

```sh
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --low-vram --one-module-at-a-time --allocator-limit-mib 3072 --out runs/qwen7b-single
```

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

Pass this modifier as `recipe` to `oneshot`. It quantizes the linear
layers except the output head. Only layers at least as wide as the MLP
down projection use the approximation.

```python
import torch
from llmcompressor.modifiers.gptq import GPTQModifier

head = model.get_output_embeddings()
targets = [
    name for name, layer in model.named_modules()
    if isinstance(layer, torch.nn.Linear) and layer is not head
]
recipe = GPTQModifier(
    targets=targets,
    scheme="W4A16",
    hessian_rank=128,
    hessian_min_width=model.config.intermediate_size,
    hessian_seed=20261127,
)
```

Explicit target names matter for GPT-NeoX. For example, Transformers
loads Pythia's `embed_out` as `lm_head`. An ignore list that contains
only the saved name can make the loader expect quantized weights for
the unquantized head. [The export example](../../examples/compress.py)
avoids that mismatch by listing the layers to quantize.

With both the [calibration](#keep-the-output-projection-on-cpu) and
[export](#compare-embeddings-on-cpu-during-export) patches, use the
standard sequential pipeline. Load `model` on CPU and supply a
`DataLoader` with one tokenized example per batch. LLM Compressor
handles the output projection and saves the checkpoint.

```python
from llmcompressor import oneshot

oneshot(
    model=model,
    processor=tokenizer,
    recipe=recipe,
    dataset=loader,
    pipeline="sequential",
    num_calibration_samples=len(loader),
    max_seq_length=256,
    shuffle_calibration_samples=False,
    stage_weights_in_pinned_memory=True,
    output_dir="runs/quantized",
)
```

For a different architecture, set `hessian_min_width` to the input
width of the layers you want to quantize with Factor GPTQ.

| Option | Default | Meaning |
| --- | ---: | --- |
| `hessian_rank` | `None` | A positive integer enables the Nyström approximation. |
| `hessian_min_width` | `1` | Minimum number of input features for an eligible layer. |
| `hessian_seed` | `0` | Seed for the local generator that draws the projection. |
| `refit_scales` | `False` | Refit symmetric grouped INT4 scales on factored layers. Requires `hessian_rank`. |

With a rank set, calibration requires a single process and `torch.nn.Linear`
targets. Layers with `in_features <= 2 * hessian_rank + 1` always use dense
GPTQ. They skip refitting, as do layers that fall back to round-to-nearest.
Omit all four options for the dense baseline.

On Qwen3-4B the default cutoff (`model.config.intermediate_size`) is
9,728, which selects the MLP `down_proj` layers. Pass `--min-width` to
change the cutoff. The [benchmark](../../benchmarks/README.md) checks
which layers used the approximation and scores the exported model.

## Tests

From the `factor-gptq` root, run the three test modules added by the patch.

```sh
python -m pytest -q ../llm-compressor/tests/llmcompressor/modifiers/gptq/test_factor_kernels.py ../llm-compressor/tests/llmcompressor/modifiers/gptq/test_factor_statistics.py ../llm-compressor/tests/llmcompressor/modifiers/gptq/test_factor_refit.py
```

For the full GPTQ suite, run `python -m pytest -q -rs tests/llmcompressor/modifiers/gptq`
from the LLM Compressor checkout. Some tests need Hub fixtures, two CUDA
devices or an Intel XPU. The [reported runs](../../docs/results.md) used
local fixtures and `USE_HUB_KERNELS=NO`.

Each optional patch includes its own regression test. From the LLM
Compressor checkout, run the command for the patch you installed.

```sh
python -m pytest -q tests/llmcompressor/pipelines/sequential/test_restructure.py::test_disabled_head_onload
python -m pytest -q tests/llmcompressor/transformers/compression/test_compress_tensor_utils.py::test_retie_cpu_embeddings_without_onloading
```

## Patch contents

[export.py](export.py) writes [adapter.patch](adapter.patch), the
[solver](../../src/factor_gptq/factor.py), the [scale refit](../../src/factor_gptq/refit.py)
and the [tests](tests) to a new UTF-8 patch with LF line endings.
It leaves out the two optional CPU offload patches.

To update the adapter, edit the upstream checkout and save the diff with
`git diff --output`. Exclude `factor.py`, `refit.py` and the `test_factor_*.py`
modules, which the exporter adds directly. The [review notes](review.md)
describe the changes and their interaction with [writeback PR #3704](https://github.com/vllm-project/llm-compressor/pull/3704).
