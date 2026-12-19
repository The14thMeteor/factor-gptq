# Native LLM Compressor integration

The patch adds an **opt-in, single-process** calibration path for
`torch.nn.Linear`. A default `GPTQModifier` remains dense. The host owns
the observer, masking, activation ordering, block kernels, model traversal
and compressed-tensors serialization. The patch has no runtime dependency
on this package.

## Build and apply

Run from the root of `factor-gptq`. Use a separate Python 3.12 environment
for the integration, with the appropriate CUDA PyTorch 2.12.1 build. The
tested base is [LLM Compressor 6bb3b35](https://github.com/vllm-project/llm-compressor/commit/6bb3b356bc3e71237e5aa63653a4122aba69d22d).
These commands use a new sibling checkout and a new patch file.

```sh
python integrations/llmcompressor/export.py runs/factor.patch
git clone https://github.com/vllm-project/llm-compressor.git ../llm-compressor
git -C ../llm-compressor switch -c codex/factor-gptq 6bb3b356bc3e71237e5aa63653a4122aba69d22d
git -C ../llm-compressor apply --check ../factor-gptq/runs/factor.patch
git -C ../llm-compressor apply ../factor-gptq/runs/factor.patch
```

Set `BUILD_TYPE=release` for the tested compressed-tensors dependency. Use
`export BUILD_TYPE=release` in a POSIX shell or `$env:BUILD_TYPE="release"`
in PowerShell. The [constraints](constraints.txt) record the versions used
for the principal dependencies. On Windows also install
`python -m pip install triton-windows==3.7.1.post27`.

```sh
python -m pip install -c integrations/llmcompressor/constraints.txt -e ../llm-compressor pytest pytest-mock pytest-rerunfailures
python -m pytest -q ../llm-compressor/tests/llmcompressor/modifiers/gptq/test_factor_kernels.py ../llm-compressor/tests/llmcompressor/modifiers/gptq/test_factor_statistics.py
```

For the full GPTQ suite use `python -m pytest -q -rs tests/llmcompressor/modifiers/gptq`
from the LLM Compressor checkout. Some upstream tests require Hub fixtures,
two CUDA devices or an Intel XPU. The tested environment used
`USE_HUB_KERNELS=NO` with local fixtures.

## Export a model

Use a local causal LM and one calibration example per line in a UTF-8 text
file. The [example](../../examples/compress.py) uses the first 32 nonempty
lines, truncates at 256 tokens and requires BF16-capable CUDA. Choose
separate data for evaluation.

```sh
python examples/compress.py ./Qwen3-4B ./calibration.txt --out runs/qwen-wide
python examples/compress.py ./Qwen3-4B ./calibration.txt --dense --out runs/qwen-dense
```

In an existing `oneshot` workflow the modifier alone changes.

```python
from llmcompressor.modifiers.gptq import GPTQModifier

recipe = GPTQModifier(
    targets="Linear", ignore=["lm_head"], scheme="W4A16",
    hessian_rank=128, hessian_min_width=9728, hessian_seed=20261127,
)
```

- `hessian_rank` defaults to `None`. A positive rank enables the sketch.
  Omit the three Hessian options for the dense control.
- `hessian_min_width` defaults to 1. The CLI uses the model's
  `intermediate_size` unless overridden by `--min-width`. The 9,728
  threshold selects Qwen3-4B's MLP down projections. For another model,
  inspect its linear layer widths. Width filtering does not inspect names.
- `hessian_seed` defaults to 0. The projection generator is local.
  The tested protocol uses 20261127. Widths `n <= 2r + 1` stay dense.
- Distributed factor calibration and non-Linear factor targets are rejected.
  Keep a dense baseline and check model quality. The [benchmark](../../benchmarks/README.md)
  verifies actual routing and reloads the exported weights.

## Maintaining the patch

[export.py](export.py) combines [adapter.patch](adapter.patch), the single
[solver source](../../src/factor_gptq/factor.py) and the [native tests](tests).
It writes UTF-8 with LF and refuses to replace a file. The adapter contains
only upstream changes to the modifier, helpers, dispatcher, LUTB guard and
recipe. Edit those in an upstream checkout and regenerate the adapter with
Git's `--output` option, excluding the exported solver and test files.

The patch applies independently of [writeback PR #3704](https://github.com/vllm-project/llm-compressor/pull/3704).
See the [review notes](review.md) before proposing it upstream. This project
does not change any existing pull request.
