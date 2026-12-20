# Weight offload experiment

Does `--low-vram` lower peak GPU memory without changing the exported
tensors or model configuration? Compare weight placement separately
for dense GPTQ and Factor GPTQ. Compare the two algorithms at the same
placement.

## Setup

Use the [W4A16 protocol](PROTOCOL.md), the same model snapshots, verified
token windows, layer selection, observer, damping and seeds. This is a
replication on known windows. The source for the original reports is
commit `8b7db93`. The new reports record the updated driver hashes.

- In the default run, load all BF16 weights onto one CUDA device before
  calibration and use LLM Compressor's normal export.
- With `--low-vram`, keep weights on CPU between subgraphs, stage transfers
  in pinned host memory and give the output head its own subgraph when
  the model exposes separate decoder blocks and a head. After calibration,
  remove the offload hooks with the weights on CPU and save there.
- Both runs use the sequential pipeline with one target per subgraph,
  CPU storage for intermediate activations and automatic GPTQ batching.
  Keep the allocator defaults. The separate writeback patch is absent.

## Checks and measurements

For each placement, run Qwen3-4B-Instruct-2507 once cold and three times
warm per method on one RTX 5090. Run Qwen2.5-0.5B, SmolLM2-1.7B and
Pythia-160m once per method and placement. Run one conversion at a time.
Use fresh processes, separate caches per method and placement, and
alternate the method order. Compare medians only within a placement.

For each model and method require identical logical tensor hashes and
`config.json` hashes across placements and repeats. Record all fallbacks.
Reload each first export and compare per-article loss sums to the other
placement and to the original report. Report any differences. Retain
the original paired perplexity test, including failures.

Measure peak allocated and reserved CUDA bytes separately across all
conversion phases, from load through export. Record peak process resident
memory through export before hashing the weights. Time calibration and
quantization separately from loading and saving. Count both calibration
and propagation subgraph forwards, including any extra head subgraph.
Scoring runs in a separate process with the entire model on GPU. Its
memory and timing are excluded from conversion measurements.

## Qwen2.5-7B

The first four comparisons used commit `faaff58`. We added
[Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796)
to test a wider MLP. The 28 `down_proj` layers have 18,944 input
features. The tokenizer files match Qwen2.5-0.5B, so use its frozen
windows and verify all token hashes.

Run one cold and three warm conversions per method and placement.
Use the same rank, observer, group size, seeds and perplexity test as
above. Compare the two placements directly. This model has no earlier
report. The primary measurement is peak allocated GPU memory from
loading through export for dense and Factor GPTQ with CPU offload.
Report the GPU-resident comparison separately. Keep all results,
including any failed perplexity bounds or tensor mismatches.
