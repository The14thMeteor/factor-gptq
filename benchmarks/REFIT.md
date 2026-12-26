# Inline scale refitting

Frozen on 2026-12-21 before scoring the integrated implementation.
Does adjusting the scales of each factored layer before propagation
preserve held-out perplexity relative to the same Factor GPTQ run with
the original scales? How much conversion time and memory does it cost?

Use `benchmarks/model.py --refit-scales --low-vram --offload-eval
--allocator-limit-mib 3072`. Compare `wide` to `refit`, with automatic
module batching and the factor patch alone. Run Qwen2.5-7B with
`--warm-runs 3` and a single export per method on Qwen2.5-0.5B,
SmolLM2-1.7B and Pythia-160m. Retain failures. The Windows test device
is one RTX 5090 with a PyTorch allocator cap. The cap excludes the CUDA
context and memory outside the allocator.

Use the original [protocol](PROTOCOL.md) for model and input revisions,
observer, seeds, layer selection, timing, cache separation, scoring and
paired article bootstrap. Both arms use the same W4A16 G128 recipe with
rank 128 on the MLP output projections. Only `refit` fits the existing
scales, once per successful factored layer, using the same damped
quadratic and a 20% limit on relative changes. Reject a row if the
rounded scales fail to reduce that quadratic. No extra forward, backward
or Hessian-vector passes over calibration data.

Require identical batching and counts of calibration and propagation
forwards, successful native reload and the same weight file size. Check
that all eligible layers were visited and record RTN fallbacks. Compare
tensor hashes across repeats **within** each arm. The INT4 codes stay
fixed during each local refit. The new layer output changes calibration
inputs downstream, so later weights can have different INT4 codes.

For each model, report both perplexity ratios and the one-sided 95%
upper bounds separately. Require both bounds to be at most 1.01 for the
non-inferiority check. This reuses known evaluation windows as a regression
test for the integration. Do not select hyperparameters on these scores or
interpret the check as evidence of improved task accuracy.
