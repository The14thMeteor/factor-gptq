# Provenance

The standalone solver was extracted from the author's earlier Factor GPTQ
experiments. The original research workspace, private drafts, model weights,
tokens, login data and cloud tooling are unnecessary for this checkout.

| Component | Origin |
| --- | --- |
| Streaming statistics, factorization and native tests | Experimental commit `ad126fbf0931f80270636b4c5715afa6c515e8ab`, reorganized here |
| Original dense control | [LLM Compressor 1ea1ef6](https://github.com/vllm-project/llm-compressor/commit/1ea1ef660912e8ce4cc705e1347736858e78c5f7) |
| Historical writeback control | Experimental commit `09cc1a526a7f49c99b04f9a234891e8a0ba7aee8` |
| Current native patch base | [LLM Compressor 6bb3b35](https://github.com/vllm-project/llm-compressor/commit/6bb3b356bc3e71237e5aa63653a4122aba69d22d) |
| Separate writeback change tested for compatibility | [PR #3704](https://github.com/vllm-project/llm-compressor/pull/3704) at `38e2bdc6096f5948ed839f1f31e98642645cbad1` |
| Calibration and evaluation | [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) and [pinned model files](../benchmarks/data/models.json) |

The historical archive condenses the earlier four-model and five-device
measurements to per-article loss sums and per-visit timing and memory.
It records original archive hashes. The packaged current reports come from
fresh conversions with the extracted integration. Both used the same frozen
article windows. This checks reproducibility on a known panel.

The native patch includes context from LLM Compressor. Its upstream
[license](../integrations/llmcompressor/upstream/LICENSE) and
[notice](../integrations/llmcompressor/upstream/NOTICE) are preserved here
for that material. No new repository-wide license has been selected.
Model and dataset terms remain with the original sources.
