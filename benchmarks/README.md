# Reproducing the benchmarks

[Experimental protocol](PROTOCOL.md) · [Results](../docs/results.md)

Run all commands from the repository root.

## Replay the saved runs

Replay runs offline on CPU with NumPy.

```sh
python -m pip install "numpy>=1.24"
python benchmarks/replay.py
python benchmarks/replay.py --low-vram
python benchmarks/replay.py --historical
```

The default command reads the [four model reports and writeback checks](../results/2026-12-19).
`--low-vram` compares [GPU and CPU weight placement](OFFLOAD.md) for both
methods on five models. It compares the recorded SHA-256 hashes of the
weight files, tensor hashes, model configurations and per-article losses.
It also checks the [offloaded scoring runs](../docs/results.md#scoring-with-cpu-offload)
and the original four model reports.
`--historical` reads the [earlier four-model and five-GPU runs](data/historical.json.gz).

Each line gives the perplexity ratio to dense GPTQ and its one-sided
95% upper confidence bound in brackets. The first pair is for `official`,
the second for `reserved`. Here is the Pythia-160m result.

```text
wide                    1.00668 [1.02540]  1.01170 [1.02278]  FAIL
```

`FAIL` means at least one upper bound exceeds 1.01. Replay raises an
exception if the recomputed values disagree with the report.

## Benchmark a single layer

```sh
python -m pip install ".[bench]"
python benchmarks/linear.py --device cpu --out runs/cpu.json
python benchmarks/linear.py --device cuda --out runs/cuda.json
```

Both devices use the same synthetic weights (128 rows, 1,024 columns)
and inputs generated on CPU. The 512 calibration rows and 256 evaluation
rows are independent draws from a shared 32-dimensional basis plus noise.

Dense GPTQ, Factor GPTQ (`rank=64`) and round-to-nearest use the same
group scales. For evaluation inputs $X$, original weights $W$ and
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

## Quantize and evaluate full models

Use the [patched LLM Compressor](../integrations/llmcompressor/README.md)
environment and a BF16-capable CUDA GPU. `--download` fetches the pinned
checkpoint and WikiText-2 files. Use a new `--out` directory and allow
several gigabytes for inputs and exports.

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

The [allocator tests](../docs/results.md#allocator-limits) used fresh
processes. To set a 4 GiB limit in a conversion or scoring worker, run
this before loading the model.

```python
import torch

total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(4 * 1024**3 / total, 0)
```

This limits PyTorch's allocator. Other GPU allocations, including the
CUDA context, can take additional memory. Set `PYTORCH_ALLOC_CONF` before
starting Python only for the runs that specify it.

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
For Pythia, Transformers renames `embed_out` to `lm_head`. When needed,
the worker adjusts the ignore list in memory during reload.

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
Both exclude the first run from warm medians. To rebuild the older code,
use the [historical revisions](../docs/provenance.md) and their original
environments.
