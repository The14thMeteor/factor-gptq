# Reproduce the measurements

Run commands from the repository root. Choose the smallest experiment that
answers your question. [Protocol](PROTOCOL.md) · [Measured results](../docs/results.md)

## Recompute the tables on CPU

Only NumPy is needed for the replay. No model files or network access are used.

```sh
python -m pip install "numpy>=1.24"
python benchmarks/replay.py
python benchmarks/replay.py --historical
```

The first command after installation reads the [four current reports](../results/2026-12-19).
The second reads [the historical measurements](data/historical.json.gz). Each
quality line gives the factor/dense perplexity ratio and its one-sided 95%
upper bound, first on the official panel and then on the reserved panel.
Both bounds must be at most 1.01. A printed `FAIL` reports an observed
quality miss. Corrupt or inconsistent measurements raise an exception.

The two studies have different timing boundaries. Current model runs report
calibration and quantization only. Historical five-device runs report load
through save. In both studies the first visit is excluded from warm medians.

## Run the single-layer reference

```sh
python -m pip install ".[bench]"
python benchmarks/linear.py --device cpu --out runs/cpu.json
python benchmarks/linear.py --device cuda --out runs/cuda.json
```

This is synthetic W4 with fixed scales. Inputs are generated on CPU from
a shared 32-dimensional basis plus independent noise. Calibration and
evaluation draw separate rows. Both methods use the same weights, group size
and data. A nearest-rounding control uses the same scale grid. Reported
error is the sum of squared output errors divided by the sum of squared
unquantized outputs. Timing includes calibration, rounding and packing.
CUDA peak is incremental above the tensors already resident. One warm-up
per method precedes three measured visits. Inspect `--help` to vary the shape.

## Rebuild a complete W4A16 model

Install the [native integration](../integrations/llmcompressor/README.md) in
a separate environment. Use a BF16-capable CUDA GPU. The first example
fetches the public pinned inputs. Downloads and exports can occupy several
gigabytes. Choose new output paths for new experiments.

```sh
python benchmarks/model.py qwen25 --download --out runs/qwen25
python benchmarks/model.py qwen3 --download --warm-runs 3 --out runs/qwen3
python benchmarks/model.py smol --download --out runs/smol
python benchmarks/model.py pythia --download --out runs/pythia
python benchmarks/replay.py runs/qwen3/report.json
```

For an offline run, supply the pinned snapshot and the parent directory of
`wikitext-2-raw-v1/`. No credentials are needed by the worker.

```sh
python benchmarks/model.py qwen3 --model-dir /models/qwen3 --corpus-dir /data/wikitext --warm-runs 3 --out runs/qwen3-local
```

The default pair is `dense` and `wide`. Add `--all-layers` for a third
method. Model aliases, thresholds, exact revisions and file digests are in
[models.json](data/models.json). All 152 article windows per model are
verified against [frozen token hashes](data/windows.json.gz) before use.
WikiText-2 raw comes from [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1).

Each method has a separate compiler cache. Each conversion runs in a fresh
process. The cold export is kept in `<out>/<method>/export` for a separate
reload. Warm exports are temporary. The driver compares every logical
tensor's name, shape, dtype and byte digest across visits. A failed run leaves
its log and measurements in place.

- `protocol.json` records code and data hashes. `inputs.json` contains the
  selected token sequences for local use.
- `cold.json` and `warm-*.json` contain per-visit time, memory, layer counts,
  fallback names, source hashes and forward-call counts.
- `token-nll.json.gz` keeps every scored token loss locally. `score.json` keeps
  article sums in frozen order. `report.json` combines visits, article sums
  and paired statistics for offline replay. Share the report without the inputs.
- For Pythia, Transformers maps the checkpoint's `embed_out` to `lm_head`.
  The worker adjusts only the in-memory ignore list during reload if needed.

## Historical archive

The archive preserves per-article losses, visit measurements, revision
identifiers and SHA-256 hashes of the original records. Decompress it as
UTF-8 JSON. The visit `seconds` array is ordered as load, setup, calibration
and quantization, export. The four original arm names `upstream`, `writeback`,
`dense` and `down` mean unmodified upstream, the old writeback patch,
both historical patches with approximation off, and both patches with
wide layers approximated. `all` is a separate all-layer ablation.

The archive reproduces historical statistics without the old project tree.
The live driver uses the current standalone patch. Rebuilding the exact old
executables would require the historical commits and their environments.
