# Refitting with a check on stored weights

The [first version](../2026-12-21-refit/) checked each row using integer
codes times the stored scales. A separate audit of the conversion found
that rounding these products to BF16 could reverse small improvements.
Add a second acceptance test for BF16 and FP16 weights. Keep the
existing scale fit, damping, clipping, selection and defaults fixed.

Repeat the [paired conversion protocol](../../benchmarks/REFIT.md) on
all four models from fresh compiler caches. Use separate processes,
alternate methods and repeat both warm measurements three times on
Qwen2.5-7B. Keep both controls, failures and per-article measurements.
Both WikiText-2 panels are regression tests. On each model compare
batching, calibration and propagation calls, file size, tensor layouts,
RTN fallbacks and control weights across the two versions.

In separate conversions, check every fitted layer's INT4 codes against
the packed export. Compare each row's damped quadratic in FP64 before and
after fitting at both precisions, first with code times scale and then
with the BF16 product. Require the extra check to eliminate all observed
row increases across these checkpoints. This is an empirical check on the
given calibration inputs and formats.

Repeat the [last-word comparison](../2026-12-21-refit/lambada/README.md)
on the same 4,858 examples as a regression test. For Qwen2.5-7B, also
score the two fixed methods on 128 additional WikiText-2 raw training
articles with no overlap with the benchmark, calibration, development,
prior evaluation or output precision checks. Use 512 tokens per article,
gold prefixes, BF16 SDPA, a batch size of two, FP32 log-softmax and all
511 next-token labels. Report PPL ratio and upper bound using the same
article bootstrap, next-token accuracy and KL to the original model.
Count instances of lower KL (by more than 0.000001 nat) on the same
position where the original model and the control are correct but
refitting changes the prediction to an error. Keep ties separate. No
parameter selection on either evaluation.
