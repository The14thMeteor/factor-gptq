# Scale refitting with BF16 weights

[Results](../../docs/results.md#scale-refitting) · [Plan](protocol.md) · [Code and model revisions](lock.json) · [Export checks](checks.json)

The four `*.json.gz` files here contain paired conversion reports with
per-article negative log likelihoods. Replay them with
[these commands](../../benchmarks/README.md#scale-refitting).
`checks.json` records the SHA-256 digests of the uncompressed reports
and token losses, along with the tensor changes. The baseline tensor
hashes match the [initial experiment](../2026-12-21-refit/) in every pair.

## Local reconstruction error

We ran [a separate conversion](../../benchmarks/check_refit.py) for each
model and version. The check recomputes the damped quadratic for each
output row in FP64 and verifies that the packed INT4 codes and stored
scales match the timed export. It uses each layer's own calibration
statistics. The upstream activations can differ between versions.

| Model | Output rows | Increases, initial check | Increases, BF16 check | Local error change, BF16 check |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 100,352 | 31 | 0 | −22.15% |
| Qwen2.5-0.5B | 21,504 | 7 | 0 | −44.00% |
| SmolLM2-1.7B | 49,152 | 5 | 0 | −14.69% |
| Pythia-160m | 9,216 | 39 | 0 | −0.75% |

For the last column we sum the quadratic errors of the BF16 weights
over the fitted rows, once before each local update and once after.
Both sums use the same inputs at each layer within the second run.
Later layers receive the updated outputs in both sums.

[Layer measurements](audit/rows.json.gz) include calls, timings and peak
GPU allocations for the extra checks. The two entries in `before`,
`after` and `increased_rows` refer to the FP32 product of each code and
scale, then to that product rounded to BF16. The FP32 check found no
increases in either version. The second check caught increases that
appeared only after rounding the weights.

```python
import gzip
import json

with gzip.open("results/2026-12-21-refit-bf16/audit/rows.json.gz") as f:
    runs = json.load(f)
for version, models in runs.items():
    for name, record in models.items():
        rows = record["rows"]
        count = sum(x["rows"] for x in rows)
        increases = [sum(x["increased_rows"][j] for x in rows) for j in (0, 1)]
        before = sum(x["before"][1] for x in rows)
        after = sum(x["after"][1] for x in rows)
        print(version, name, len(rows), count, increases, f"{after/before-1:.2%}")
```

## Model predictions

- [LAMBADA validation](lambada/README.md) covers both exports and the
  original model on the same 4,858 items used in the initial experiment.
- [WikiText-2](fresh/README.md) covers 71 additional articles for
  Qwen2.5-7B. We [revised the count](article-count.md) before evaluating
  the models, after checking how many unused articles had 512 tokens.

These two evaluations used a full GPU load on one RTX 5090. They took
217.0 s across 1,940 forward calls including four pairs of reload checks.
Peak allocated memory was 18.13 GiB. The 3,072 MiB allocator limit in the
conversion benchmark applies to conversion and its two original
perplexity panels only.
