# Qwen2.5-7B on an RTX 3080

[Results](../../docs/results.md#rtx-3080) · [Memory traces](memory.json.gz) ·
[Model and data revisions](../../benchmarks/data/models.json)

We used a 10 GB RTX 3080 with a 40 GiB host memory limit on Linux.
A separate process held a CUDA tensor until conversion, export, reload
and scoring finished. This measures what fits in the remaining memory
on this card. We did not test a physical 3 GB or 4 GB GPU.

## Replay the measurements

From the repository root, run `peaks.py` to recompute the observed peaks
and compare the stored SHA-256 hashes of the exports and token losses.
It uses only the Python standard library. `wide` denotes Factor GPTQ.
`Peak MiB` is the largest observed drop in free memory during a worker's
lifetime. For a failed run it only covers the period before failure.

```sh
python results/2026-12-21/peaks.py
```

`peaks.py` also checks the saved batch lists and export hashes for the
text controls and recomputes their perplexities. For the fixed-length
benchmark, install NumPy and use `replay.py` to recompute the results
on both [WikiText-2 panels](../../benchmarks/PROTOCOL.md).

```sh
python benchmarks/replay.py results/2026-12-21/paired-full.json.gz \
  results/2026-12-21/paired-warm.json.gz \
  results/2026-12-21/factor-4096.json.gz results/2026-12-21/factor-3072.json.gz
```

[`memory.json.gz`](memory.json.gz) contains the hardware and software
versions, GPU samples, layer batch counts, checkpoint file hashes and
SHA-256 digests of the uncompressed per-token loss records. Each sample
in `samples_us_free_bytes` gives microseconds since the first reading
and free GPU memory in bytes. To recover the sampled peak for a worker,
subtract its smallest reading from `free_at_launch`. The sampling interval
was about 20 ms. The failed dense run has a trace and an allocation error
but no perplexity report.

## Run the benchmark

Use the [LLM Compressor integration](../../integrations/llmcompressor/README.md)
and a dedicated Linux host with one GPU visible to both CUDA and NVML.
We used the benchmark code at `d523677`. The full-card comparison
downloads and verifies the files. Supply `--model-dir` and
`--corpus-dir` instead if the files are already available locally.

```sh
python -m pip install nvidia-ml-py==13.620.70
mkdir -p runs
python results/2026-12-21/monitor.py --free-mib 0 --out runs/paired-full \
  benchmarks/model.py qwen25-7b --download --low-vram --offload-eval \
  --out runs/paired-full
python benchmarks/model.py qwen25-7b --low-vram --offload-eval \
  --warm-runs 3 --out runs/paired-warm
python results/2026-12-21/monitor.py --free-mib 4096 --out runs/factor-4096 \
  benchmarks/model.py qwen25-7b --low-vram --offload-eval --factor-only \
  --out runs/factor-4096
```

[`monitor.py`](monitor.py) records free memory before launching the
benchmark. The holder's allocation rounds up, leaving 4,094.125 MiB
for the 4,096 MiB target and 3,070.125 MiB for 3,072 MiB. The first
`--out` names the trace prefix and the second names the benchmark
directory. Use a new name for each run. Omit `--factor-only` for the
dense-first control. Use `--free-mib 0` to sample an unrestricted run.
Neither process sets a PyTorch allocator limit.

The timing runs start from separate empty compiler caches. Each method
reuses its own cache for three subsequent conversions. The order swaps
on each repetition. We score the initial export of each method once
and compare the tensor and configuration hashes on every repetition.

To run on a smaller card directly, use [the Factor GPTQ command](../../README.md#benchmarks)
without the memory holder. Host memory still matters. The scoring
worker alone peaked at 19.85 GiB with 3,070 MiB of free GPU memory.

The `writeback-*` comparisons add the separate
[writeback patch](../../integrations/llmcompressor/README.md#optional-writeback-patch).
The `head-3072` probe starts from that version and keeps the ignored
output projection on CPU during calibration. `head-full` repeats the
same change without the writeback patch or memory holder. The exact
change is under `head_probe.patch` in the trace archive. It assumes the untied,
unquantized output layer of this checkpoint. It is excluded from
the default integration.

## Text export example

The `text-*` runs used [compress.py](../../examples/compress.py) with
`--low-vram`. To reproduce the input, decode each of the 32 calibration
windows in `runs/paired-full/inputs.json` with the pinned tokenizer and
`clean_up_tokenization_spaces=False`. Normalize each line with
`" ".join(text.split())` and write it to `calibration.txt` in UTF-8 with
an LF after each line. The SHA-256 digest and lengths after tokenization
are under `variable_input` in the trace archive.

```sh
python results/2026-12-21/monitor.py --free-mib 4096 --out runs/text-4096 \
  examples/compress.py runs/inputs/qwen25-7b calibration.txt --low-vram \
  --out runs/text-4096
```

For `text-stock-3072`, change both output names and request 3,072 MiB.
For `text-3072`, repeat at that budget with the writeback patch applied.
The text round trip changes the calibration tokens. We compared the text
exports with each other. After finding a weight difference, we repeated
`text-stock-3072` and scored both distinct exports on the original two
panels with 3,070 MiB free. These follow-up scores are separate from the
fixed-window comparison. The trace archive includes the follow-up plan,
scoring script, per-article loss sums and token-loss hashes under
`variable_input`.

The batching controls use the factor patch alone. The archive includes
the exact changes to `examples/compress.py` at `d523677` under
`variable_input.patches`. Each run records the ordered module groups in
`checkpoints.example.batches`.

| Run | Change to automatic batching |
| --- | --- |
| `text-split-4096` | Split the K/V pair only in block 17, counting from zero. |
| `text-replay-4096` | Reproduce all 191 groups from `text-stock-3072`. |
| `text-single-3072`, `text-single-4096` | Set `batched_quantization=1` for all modules. |

Both `text-single-*` runs produced the same weights as `text-stock-3072`.
Only the recipe changed from `auto` to `1`. The RTX 3080 runs set the
modifier option directly.

### Checking the command-line option

We [tested the new flag on an RTX 5090](cli-windows.json) under Windows,
with and without the writeback patch. In both installations,
`--one-module-at-a-time` gave the same 196 module batches and seven files
as setting `batched_quantization=1` directly. Without the flag, the files
matched the [previous default export](../2026-12-20/example-allocator.json.gz).
The RTX 3080 and RTX 5090 still produced different weights with one
module per batch. These checks cover export only.
