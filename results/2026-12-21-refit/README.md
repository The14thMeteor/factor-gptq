# Initial scale check

This [experiment](../../benchmarks/REFIT.md) used the first version of
`refit_scales`. It checked the quadratic after rounding the scales. For
BF16 models the subsequent rounding of each dequantized weight could
reverse the gain. An independent FP64 calculation found 82 such rows
across the four models. The [current version](../2026-12-21-refit-bf16)
also checks the weights at the layer's precision.

To reproduce this earlier implementation, apply [scales-only.patch](scales-only.patch)
to a separate copy of the current Factor GPTQ sources, then regenerate
the LLM Compressor integration. The diff only removes the extra check.
Use [lock.json](lock.json) to verify the original solver and patch hashes.

```sh
git apply --check results/2026-12-21-refit/scales-only.patch
git apply results/2026-12-21-refit/scales-only.patch
python integrations/llmcompressor/export.py runs/initial-refit.patch
```

[checks.json](checks.json) records SHA-256 digests of each uncompressed
report and token-loss file. The raw token losses remain in the run
directories. The portable reports contain all per-article sums.
The `same_baseline` field compares the tensor fingerprint of the
unmodified Factor GPTQ export to the earlier calibration run. The
[last-word scores](lambada/README.md) use these initial checkpoints.
