# Reproducing the benchmarks

[Experimental protocol](PROTOCOL.md) · [Results](../docs/results.md)

Run these commands from the repository root. You can [check the published
numbers](#replay-the-saved-runs) on CPU or [repeat the conversions](#quantize-and-evaluate-full-models)
on a CUDA GPU.

## Replay the saved runs

To recompute perplexity and its confidence bounds from the saved article
losses, all you need is NumPy.

```sh
python -m pip install "numpy>=1.24"
python benchmarks/replay.py
python benchmarks/replay.py --low-vram
python benchmarks/replay.py --historical
python benchmarks/replay.py results/2026-12-21-refit-bf16/qwen25-7b.json.gz
```

| Command option | What it checks |
| --- | --- |
| No option | The [original four models and writeback results](../results/2026-12-19) |
| `--low-vram` | The same checks plus [weight placement](OFFLOAD.md) on five models and [scoring with CPU offload](../docs/results.md#scoring-with-cpu-offload) |
| `--historical` | [Earlier runs on five GPUs](data/historical.json.gz) |
| A report path | The runs in that file, including the optional [scale refit](#scale-refitting) |

The weight placement check compares hashes of the files and tensors,
model configurations and per-article losses.

For example, Pythia-160m produced this line. Each ratio compares
perplexity with the baseline, followed by the one-sided 95% upper bound
in brackets. The first pair is for `official` and the second for `reserved`.

```text
wide                    1.00668 [1.02540]  1.01170 [1.02278]  FAIL
```

`FAIL` means at least one upper bound exceeds 1.01. Here the increase on
`official` was 0.67%, but the upper bound was 2.54%. See the [Pythia
comparison](../docs/results.md#pythia-160m) for both sets. A mismatch
between the saved and recomputed results raises an exception.

Dense GPTQ is the baseline for the main comparison. For scale refitting,
the baseline is Factor GPTQ with the original group scales.

## Benchmark a single layer

```sh
python -m pip install ".[bench]"
python benchmarks/linear.py --device cpu --out runs/cpu.json
python benchmarks/linear.py --device cpu --refit-scales --out runs/refit.json
python benchmarks/linear.py --device cuda --out runs/cuda.json
```

Both devices use the same synthetic weights (128 rows, 1,024 columns)
and inputs generated on CPU. The 512 calibration rows and 256 evaluation
rows are independent draws from a shared 32-dimensional basis plus noise.

Dense GPTQ, Factor GPTQ (`rank=64`) and round-to-nearest use the same
initial group scales. `--refit-scales` adds a Factor GPTQ run that adjusts
the scales after rounding. For evaluation inputs $X$, original weights $W$ and
dequantized weights $Q$, the relative squared output error is

$$
\frac{\lVert X(W-Q)^\top\rVert_F^2}{\lVert XW^\top\rVert_F^2}.
$$

Each GPTQ method runs once to warm up, then three times to measure
calibration, quantization and packing. CUDA memory is the peak increase
over the allocation at the start of each run. Use `--weight-dtype` to
change how the input weights are stored. Calibration and error
measurements use FP32.

For the [width comparison](../docs/results.md#wider-layers), run once at each
width (9728, 16384 and 24576), using a separate output file. The reported
peak is the maximum `extra_cuda_peak_bytes` in each method's `runs` array.

```sh
python benchmarks/linear.py --device cuda --rows 2560 --width 16384 --rank 128 --out runs/linear-16384.json
python benchmarks/linear.py --device cuda --rows 2560 --width 9728 --rank 128 --weight-dtype bfloat16 --out runs/linear-bf16.json
```

The [layer archive](../results/2026-12-20/layers.json.gz) includes three
versions of the solver. The `final` runs use `c008600`. All versions used
the same benchmark script from `e8d149b` with the solver chosen by
`PYTHONPATH`. The `paired_timings` section records a separate comparison
in one process. The first pair in each case is a warm-up.

## Scale refitting

Use the [patched LLM Compressor](../integrations/llmcompressor/README.md)
to compare Factor GPTQ with its original scales (`wide`) against
the same recipe with [refitting](REFIT.md) enabled (`refit`).

```sh
python benchmarks/model.py qwen25-7b --download --low-vram --offload-eval --allocator-limit-mib 3072 --warm-runs 3 --refit-scales --out runs/refit-7b
python benchmarks/replay.py runs/refit-7b/report.json
```

For `qwen25`, `smol` and `pythia`, set `--warm-runs 0` and choose a
new output directory for each model. Replay the [saved reports](../results/2026-12-21-refit-bf16)
on CPU by passing the `.json.gz` paths to `replay.py`.

To verify the local error and the codes in the saved checkpoint, keep
the run directory and rerun the conversion with [check_refit.py](check_refit.py).
Use the same model directory and patched environment. For the download
command above, the local inputs are in `runs/inputs/qwen25-7b`.

```sh
python benchmarks/check_refit.py qwen25-7b runs/inputs/qwen25-7b runs/refit-7b runs/check-7b.json
```

This check recomputes the damped quadratic in FP64 for each output
row. The two columns compare FP32 products of codes and scales, then
the same products rounded to BF16. The script also checks that the
packed INT4 codes match the ones chosen before fitting. Its timings
include the checks. Use the original run for performance comparisons.

## Quantize and evaluate full models

Install the [LLM Compressor patch](../integrations/llmcompressor/README.md)
and use a CUDA GPU with BF16 support. `--download` fetches the pinned
checkpoint and WikiText-2 files. Use a new `--out` directory for each
run. If both the full model and the dense baseline exceed GPU memory,
[start with a Factor GPTQ run using CPU offload](#scoring-with-cpu-offload).

```sh
python benchmarks/model.py qwen3 --download --warm-runs 3 --out runs/qwen3
python benchmarks/model.py qwen25 --download --out runs/qwen25
python benchmarks/model.py smol --download --out runs/smol
python benchmarks/model.py pythia --download --out runs/pythia
python benchmarks/replay.py runs/qwen3/report.json
```

For local files, point `--model-dir` to the checkpoint and `--corpus-dir`
to the directory containing `wikitext-2-raw-v1/`.

```sh
python benchmarks/model.py qwen3 --model-dir /models/qwen3 --corpus-dir /data/wikitext --warm-runs 3 --out runs/qwen3-local
```

### Weight offload

Repeat any model command with `--low-vram` and a new output directory.
The option applies to both GPTQ methods.

```sh
python benchmarks/model.py qwen3 --download --low-vram --warm-runs 3 --out runs/qwen3-offload
python benchmarks/model.py qwen25-7b --download --warm-runs 3 --out runs/qwen25-7b
python benchmarks/model.py qwen25-7b --download --low-vram --warm-runs 3 --out runs/qwen25-7b-offload
python benchmarks/replay.py runs/qwen3-offload/report.json
```

The conversion report separates peak allocated GPU memory, memory reserved
by the CUDA allocator and peak process resident memory on the host.
Scoring loads the full model onto the GPU in a separate process by default.
For conversion alone, use [compress.py](../integrations/llmcompressor/README.md)
with `--low-vram`.

### Output projection

Run `python benchmarks/compare_head.py` to check the patch files,
calibration reads and [saved results](../results/2026-12-21-head/pairs.json.gz).
The script prints peak allocated and reserved MiB from loading through
export. It also checks the standard pipeline's outputs and the
[allocator limits](../results/2026-12-21-head/cli.json) for conversion
and scoring. The archive includes per-window loss sums and hashes of
the uncompressed per-token loss files.

`stock` denotes native GPTQ with automatic batching, `one` runs one
module at a time, and `factor` uses Factor GPTQ with `--low-vram`.
Each comparison starts from the unmodified implementation of that
method. The suffix identifies the calibration patch (`head`), the
export patch (`save`) or both patches (`both`).

To repeat the [native GPTQ comparison](../docs/results.md#output-projection),
start with a clean, editable install of [LLM Compressor at `6bb3b35`](https://github.com/vllm-project/llm-compressor/commit/6bb3b356bc3e71237e5aa63653a4122aba69d22d).
The benchmark uses a CPU-loaded model, LLM Compressor's default subgraph
boundaries and its own export path. It needs no Factor GPTQ patch.

```sh
python benchmarks/model.py qwen25-7b --download --native-gptq --offload-eval --out runs/head-before
git -C ../llm-compressor apply ../factor-gptq/integrations/llmcompressor/output-head.patch
python benchmarks/model.py qwen25-7b --download --native-gptq --offload-eval --out runs/head-after
python benchmarks/compare_head.py runs/head-before runs/head-after
```

Use `--warm-runs 3` for three additional conversions or
`--one-module-at-a-time` to disable automatic batching. Apply the same
options to both runs. For the Factor GPTQ comparison, install the
[Factor patch](../integrations/llmcompressor/README.md#installation) on
both sides and replace `--native-gptq` with `--factor-only --low-vram`.
This mode uses a separate output subgraph and saves on CPU.

To isolate [embedding comparison during export](../integrations/llmcompressor/README.md#compare-embeddings-on-cpu-during-export),
use `embedding-save.patch` in place of `output-head.patch`. To measure
both changes together, apply both patches before the second run.

The [data-free example](../results/2026-12-21-head/datafree.py) shows the
effect of `embedding-save.patch` alone. It uses LLM Compressor's
`QuantizationModifier` with no calibration dataset. Run it in a fresh
process on the original checkout and again with only the export patch.
Use a new output directory each time. Omit the final argument to remove
the 2 GiB PyTorch allocator limit.

```sh
python results/2026-12-21-head/datafree.py ./Qwen2.5-7B runs/datafree-7b 2048
```

To reproduce the [3 GiB Factor GPTQ run](../docs/results.md#factor-gptq-with-the-standard-pipeline),
install the Factor GPTQ patch and both optional patches. Leave
`PYTORCH_ALLOC_CONF` unset and set the 3 GiB limit on the command line. `--standard-offload` loads the model on CPU and stages weights
in pinned memory. It keeps the default subgraphs and saves via `oneshot`.

```sh
python benchmarks/model.py qwen25-7b --download --factor-only --standard-offload --offload-eval --allocator-limit-mib 3072 --out runs/standard-3g
```

For an uncapped control, omit `--allocator-limit-mib 3072` and change
`--out`. Compare the two directories with `compare_head.py`. Hold
the allocator settings fixed when comparing different patches.

For the [variable-length runs](../docs/results.md#variable-length-text-on-the-rtx-5090),
use `runs/standard-3g/inputs.json` and the
[text preparation steps](../results/2026-12-21/README.md#text-export-example).
The example tokenizes the text again, yielding 247–256 tokens per line.

```sh
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --standard-offload --allocator-limit-mib 4096 --out runs/text-4g
```

Repeat with `3072` and a fresh output directory for each set of patches.
Compare files only within the same batching policy. To repeat the
single-module trials, add `--one-module-at-a-time` to both commands.

### Scoring with CPU offload

With `--offload-eval`, each decoder block processes all articles before
the next block moves to the GPU. LLM Compressor stores the intermediate
activations in host memory. The benchmark computes cross-entropy in chunks
of 64 tokens to limit FP32 memory use while the output head is on the GPU.
The option is independent of `--low-vram`.

If the dense GPTQ baseline exceeds the available memory, use
`--factor-only` to quantize, export and reload Factor GPTQ alone. The
report gives perplexity for each panel. A paired comparison requires
both methods.

```sh
python benchmarks/model.py qwen25-7b --download --low-vram --offload-eval --out runs/qwen7b-offload-eval
python benchmarks/model.py qwen25-7b --download --low-vram --offload-eval --factor-only --out runs/qwen7b-factor
python benchmarks/replay.py runs/qwen7b-factor/report.json
```

For a 7B run with limited free GPU memory, see the [RTX 3080
measurements](../results/2026-12-21/README.md). The memory monitor
records device-wide usage throughout conversion and scoring.

To check `--offload-eval`, rescore each of the ten original CPU-offloaded
exports in a fresh process on the same RTX 5090. Use the original
`inputs.json` and `cold.json` files and a 4 GiB allocator limit. Keep
SDPA, BF16, one article per subgraph call and the original order.
Require identical per-token losses, article sums and perplexity bounds
for the same checkpoint. Record failures.
Report scoring time and memory separately from conversion.

Compare against the GPU-resident scores and the earlier implementation
at `43bdcc0`, which transfers each weight for every article. Record
whole-model and subgraph forward counts separately. Reusing the same
articles checks numerical agreement with the original evaluation.

### Allocator limits

Use `--allocator-limit-mib 4096` for a 4 GiB cap. The conversion and
scoring processes each call `torch.cuda.set_per_process_memory_fraction`
with the same limit. The CUDA context and other GPU allocations can
use additional memory. Some [earlier controls](../docs/results.md#allocator-limits-on-qwen25-7b)
capped only the conversion process. Set `PYTORCH_ALLOC_CONF` before
starting Python for runs that specify it.

To repeat the [7 GiB comparison](../docs/results.md#allocator-limits-on-qwen25-7b),
set `PYTORCH_ALLOC_CONF=max_split_size_mb:512` for both native GPTQ
runs and add `--one-module-at-a-time --allocator-limit-mib 7168`.
The original implementation ran out of memory in the final decoder
block. Compare the patched run with an uncapped run using the same
batching policy. Each worker writes a log even if conversion fails.

For the [Windows measurements](../docs/results.md#dedicated-gpu-memory-on-windows),
we sampled `GPU Process Memory(pid_<worker>_*)\Dedicated Usage` for the
Python worker on one GPU. We waited 50 ms between reads. The actual
median interval was 62 ms. The archive stores elapsed milliseconds and
bytes. A null reading means the counter disappeared during shutdown.
`replay.py --low-vram` recomputes the maximum from the valid samples.

### Inputs and methods

Before quantization the driver verifies the [model files](data/models.json),
[WikiText-2 files](inputs.py) and [token hashes](data/windows.json.gz)
for all 152 windows per model. Each window comes from a different article.

| Set | Source | Articles | Tokens per article |
| --- | --- | ---: | ---: |
| Calibration | Training split | 32 | 256 |
| `official` | Validation and test splits | 12 + 12 | 1,024 |
| `reserved` | Training split, disjoint from calibration | 96 | 512 |

The driver compares `dense` (full Hessian) with `wide` (approximation on
wide MLP projections). `--all-layers` adds a third method, `all`, for
all eligible layers. The worker verifies layer selection and packing.

Each run starts a new process. Methods alternate order and have separate
compiler caches. The first export is kept for scoring. Later exports are
temporary and must match it in tensor names, shapes, dtypes and bytes.

### Output files

| Path under `--out` | Contents |
| --- | --- |
| `protocol.json` | Run settings and hashes of the code, protocol and inputs |
| `inputs.json` | Token IDs for all windows |
| `<method>/cold.json`, `<method>/warm-*.json` | Phase times, peak memory, layer counts, fallbacks and forward counts |
| `<method>/export/` | First compressed checkpoint |
| `<method>/token-nll.json.gz` | Negative log-likelihood of each scored token |
| `<method>/score.json` | Per-article sums after reloading the checkpoint |
| `report.json` | Conversion measurements, article sums and paired statistics for replay |

Scoring uses teacher forcing and skips each window's first token.
The benchmark retains the original Pythia recipe so that its results
remain comparable. The worker maps `embed_out` to `lm_head` in the
ignore list at load time. The [standalone export example](../examples/compress.py)
lists the target layers explicitly, so its [Pythia checkpoints](../docs/results.md#checkpoint-loading)
load without that adjustment.

## Historical archive

| Key | LLM Compressor configuration |
| --- | --- |
| `upstream` | Original dense GPTQ |
| `writeback` | Earlier writeback patch alone |
| `dense` | Both earlier patches, approximation disabled |
| `down` | Both earlier patches, approximation on wide MLP projections |
| `all` | Both earlier patches, approximation on all eligible layers |

In each `seconds` array the four values are `load`, `setup`, `quantize`
and `export`, in that order. Historical timings include all four phases.
Current timings cover only `quantize` (calibration and quantization).
Both exclude the first run when computing median warm times. To rebuild the older code,
use the [historical revisions](../docs/provenance.md) and their original
environments.
