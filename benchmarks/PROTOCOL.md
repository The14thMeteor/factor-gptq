# W4A16 conversion protocol

Frozen on 2026-12-19 before testing the extracted implementation. This repeats the
original panels to check a port. They are already known, so this is a replication,
not an independent model-selection study.

**Question.** Against dense GPTQ on the same patched checkout, does changing the
second moment only in the wide MLP projections reduce warm calibration and
quantization time or peak allocated GPU memory, with a one-sided 95% bound on
the perplexity ratio at most 1.01 on **each** evaluation panel?

- Use the pinned revisions and file hashes in [models.json](data/models.json).
  Run Qwen3-4B with a cold run and three warm runs per method. Check quality on
  Qwen2.5-0.5B, SmolLM2-1.7B and Pythia-160m with one cold export each. Compare
  `dense` to `wide`. The optional `all` ablation is separate. Pythia was a
  negative case in the original study. Keep failures.
- One CUDA device, BF16 weights and calibration, SDPA, W4A16 G128, the native
  `imatrix_mse` observer, weight activation ordering, damping 0.01, block size
  128, seed 20261127, rank 128. Ignore the output head. Keep the original
  solver on narrow layers. Process one sequential target per subgraph and
  offload to CPU. Do not tune on evaluation results.
- Use 32 distinct WikiText-2 raw training articles × 256 tokens for calibration.
  The official panel uses 12 validation and 12 test articles × 1,024 tokens.
  The reserved panel uses 96 disjoint training articles × 512 tokens.
  [windows.json.gz](data/windows.json.gz) pins split, first row, exclusive stop
  row, token offset and SHA-256 of unsigned little-endian 32-bit token IDs.
  Rebuild without special tokens and verify all hashes before quantization.
- Start each visit in a fresh process. Isolate CUDA, Inductor and Triton caches
  by method. Alternate method order. Report the first run separately. Use the
  median of warm visits only. Synchronize CUDA at phase boundaries. Time from
  application of the recipe to the start of export. Report peak PyTorch bytes
  allocated across conversion, including loading and saving. No inference timing.
- Require all targeted layers to pack and route as specified. Report RTN fallbacks.
  Compare logical tensor fingerprints across repeats. Reload the first export
  natively. Score each window separately with teacher forcing, excluding the
  first token. Save per-token losses in the run directory and per-article sums
  in the portable report. Count calibration and propagation subgraph forwards,
  scoring forwards, and tokens. No backward or Hessian-vector calls.
- Pair articles by frozen window. Compute the factor minus dense mean
  cross-entropy per article. Sample articles with replacement using NumPy
  PCG64(20261219), 10,000 replicates per panel. Exponentiate the 95th percentile
  (linear interpolation) of mean differences. No pooling across models or GPUs.
  Keep point ratios, bounds and all failures. A performance result applies only
  to the stated model, device, machine and software stack.
