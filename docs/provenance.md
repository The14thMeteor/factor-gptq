# Code and data sources

The standalone solver and LLM Compressor tests grew out of earlier
Factor GPTQ experiments. The [patch exporter](../integrations/llmcompressor/export.py)
uses the same [solver](../src/factor_gptq/factor.py) as the PyTorch package.

## LLM Compressor revisions

| Experiment | Revision |
| --- | --- |
| Base for the Factor GPTQ, calibration and export patches | [LLM Compressor `6bb3b35`](https://github.com/vllm-project/llm-compressor/commit/6bb3b356bc3e71237e5aa63653a4122aba69d22d) |
| Separate writeback optimization | [PR #3704](https://github.com/vllm-project/llm-compressor/pull/3704) at `38e2bdc6096f5948ed839f1f31e98642645cbad1` |
| Historical dense baseline | [LLM Compressor `1ea1ef6`](https://github.com/vllm-project/llm-compressor/commit/1ea1ef660912e8ce4cc705e1347736858e78c5f7) |
| Historical writeback patch | `09cc1a526a7f49c99b04f9a234891e8a0ba7aee8` |
| Historical factor and writeback patches combined | `ad126fbf0931f80270636b4c5715afa6c515e8ab` |

## Models and data

[models.json](../benchmarks/data/models.json) lists the checkpoint revisions
and file hashes. Calibration and evaluation use
[WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1).
[windows.json.gz](../benchmarks/data/windows.json.gz) records the article
boundaries, token offsets and token hashes for each tokenizer.

The [2026-12-19 reports](../results/2026-12-19) used the driver at
`8b7db93` and the [original protocol](../benchmarks/PROTOCOL.md).
The [weight offload experiment](../benchmarks/OFFLOAD.md) at `faaff58` used
the same inputs with an updated driver. The [reports](../results/2026-12-20)
record the driver hashes and include separate writeback checks.

Both experiments reuse known evaluation windows to check reproducibility.

We added [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796)
in `f63a5b1` to measure memory at a larger input width. Its tokenizer
files match those of Qwen2.5-0.5B. Both models used the same 152 verified
token windows. The 7B comparisons use the original perplexity criterion.

The [output projection experiments](results.md#output-projection) cover
all five checkpoints in `models.json`. The [archive](../results/2026-12-21-head/pairs.json.gz)
records the patch hashes. The [compatibility checks](../results/2026-12-21-head/checks.json)
list the revisions of three additional models tested on synthetic inputs.

The [historical archive](../benchmarks/data/historical.json.gz) covers
four models and five GPUs. It preserves per-article loss sums, timing and
memory measurements for each run, and SHA-256 hashes of the original
records. See the [reproduction guide](../benchmarks/README.md) for the
archive fields and commands.

## Licensing

The patches include material from LLM Compressor. Its
[license](../integrations/llmcompressor/upstream/LICENSE) and
[notice](../integrations/llmcompressor/upstream/NOTICE) accompany that
material. This repository has no separate project-wide license.
The models and dataset retain their original terms.
