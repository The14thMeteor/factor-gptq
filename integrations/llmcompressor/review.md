# How the patch changes GPTQModifier

The patch adds an optional approximation to the layer Hessian in
`GPTQModifier`. It applies to [LLM Compressor `6bb3b35`](https://github.com/vllm-project/llm-compressor/commit/6bb3b356bc3e71237e5aa63653a4122aba69d22d)
independently of [writeback PR #3704](https://github.com/vllm-project/llm-compressor/pull/3704).

## Calibration and rounding

Setting `hessian_rank` requires a single process and `torch.nn.Linear`
targets. Eligible layers collect the diagonal and a random projection
of the Hessian from the same masked inputs as dense GPTQ. Other layers
keep the full Hessian. `GPTQLutBModifier` stays dense.

The batch planner counts the two projection-sized matrices, the
diagonal, block factors, solver workspace and observer parameters.
The [solver](../../src/factor_gptq/factor.py) uses the existing Triton or
PyTorch kernel with the observer's scales and zero points. The output
format is unchanged.

With `refit_scales=True`, the modifier uses the original weights and the
unpermuted factors to [fit the scales](../../docs/algorithm.md#refitting-group-scales)
before `update_batch_qparams`. Both the dequantized weights and their
scales change together. The logged GPTQ loss still describes the rounding
step. The planner includes temporary storage for one tile of rows.
For BF16 and FP16 layers, the fit rejects a row if multiplying codes
by the new scales and casting to the layer's dtype erases the gain.

## Compatibility and quality

With the approximation disabled, Qwen3-4B exports matched upstream tensor
for tensor, both with and without the writeback patch. With it enabled,
rounding decisions can change the activations used to calibrate later
layers. Four of the five [models tested](../../docs/results.md#perplexity) met the
perplexity criterion on both evaluation sets. Pythia-160m missed it on both.

A two-process Gloo test confirmed that the modifier rejects distributed
Factor GPTQ. A separate CPU run of the dense synchronization test failed
on both checkouts because the upstream broadcast helper defaults to
`skip_cpu=True`. With `skip_cpu=False` in that test, the weights, scales,
global scales and zero points matched byte for byte across processes and
checkouts. The patch leaves this default unchanged. The two-GPU NCCL and
Intel XPU tests remain unverified.

## Layer selection

The [example recipe](README.md#recipe-options) sets `hessian_min_width`
to 9,728 for Qwen3-4B. That selects the MLP down projections. On other
architectures the same cutoff may also match fused projections or
experts. The cutoff chooses a Hessian representation for layers already
targeted by the recipe. Narrower layers still get quantized.
