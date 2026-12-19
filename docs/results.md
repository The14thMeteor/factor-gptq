# Benchmark results

On an RTX 5090, converting Qwen3-4B-Instruct-2507 with Factor GPTQ used
1,050.1 MiB less peak GPU memory than dense GPTQ. Median calibration and
quantization time fell from 33.59 to 29.79 seconds. We measured offline
conversion only.

## GPU memory

Both methods used [LLM Compressor](../integrations/llmcompressor/README.md)
with W4A16, groups of 128 weights and the default `imatrix_mse` observer.
With `hessian_rank=128`, the width cutoff selected only the MLP output
projections. All other targeted layers used dense GPTQ.

| Model and report | Width cutoff | Layers with `rank=128` / total quantized | Dense GPTQ | Factor GPTQ |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-4B-Instruct-2507](../results/2026-12-19/qwen3.json.gz) | 9,728 | 36 / 252 | 9,502.6 MiB | 8,452.5 MiB |
| [Qwen2.5-0.5B](../results/2026-12-19/qwen25.json.gz) | 4,864 | 24 / 168 | 1,396.1 MiB | 1,105.5 MiB |
| [SmolLM2-1.7B](../results/2026-12-19/smol.json.gz) | 8,192 | 24 / 168 | 4,519.6 MiB | 3,800.9 MiB |
| [Pythia-160m](../results/2026-12-19/pythia.json.gz) | 3,072 | 12 / 48 | 511.2 MiB | 386.0 MiB |

For each method we report the maximum of `torch.cuda.max_memory_allocated()`
across all runs and phases, from loading through export.

## Perplexity

We calibrated on 32 WikiText-2 training articles (256 tokens each), then
reloaded the compressed models and scored the same two sets as in the
[original experiment](provenance.md).

- `official` uses 12 validation and 12 test articles, 1,024 tokens each.
- `reserved` uses 96 other training articles, 512 tokens each.

The ratio is Factor GPTQ perplexity divided by dense GPTQ perplexity.
The [protocol](../benchmarks/PROTOCOL.md) requires a one-sided 95% upper
confidence bound of **1.01** or less on each set. Each bound uses 10,000
paired bootstrap samples of articles.

| Model | Official ratio | Upper bound | Reserved ratio | Upper bound | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-4B-Instruct-2507 | 0.98894 | 0.99441 | 0.99146 | 0.99534 | Pass |
| Qwen2.5-0.5B | 0.99516 | 1.00070 | 0.99685 | 1.00016 | Pass |
| SmolLM2-1.7B | 0.98638 | 0.99158 | 0.98509 | 0.98891 | Pass |
| Pythia-160m | 1.00668 | 1.02540 | 1.01170 | 1.02278 | **Fail** |

Pythia-160m missed the threshold on both sets. On `official` the point
estimate was below 1.01, but the upper bound reached 1.02540.

## Qwen3-4B conversion time

Timing starts when LLM Compressor applies the recipe and stops before
export. Each run starts a fresh process. The two methods have separate
compiler caches and alternate execution order.

| Method | Cold | Warm 1 | Warm 2 | Warm 3 | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense GPTQ | 35.016 s | 34.751 s | 33.588 s | 26.023 s | 33.588 s |
| Factor GPTQ | 30.691 s | 30.017 s | 29.793 s | 28.451 s | 29.793 s |

Factor GPTQ was faster in two of three warm runs, with an 11.3% lower
median. We did not control GPU clocks or background activity.
The other models had only one cold run per method.

## Writeback optimization

Four [additional Qwen3-4B conversions](../results/2026-12-19/controls.json)
isolate the effect of the [writeback patch](https://github.com/vllm-project/llm-compressor/pull/3704)
at `38e2bdc`. These runs shared compiler caches, so we omit their timings.

| LLM Compressor checkout | Dense GPTQ | Factor GPTQ |
| --- | ---: | ---: |
| [Upstream 6bb3b35](https://github.com/vllm-project/llm-compressor/commit/6bb3b356bc3e71237e5aa63653a4122aba69d22d) | 9,502.6 MiB | — |
| Upstream + factor patch | 9,502.6 MiB | 8,452.5 MiB |
| Upstream + writeback | 9,312.6 MiB | — |
| Upstream + both patches | 9,312.6 MiB | 8,212.0 MiB |

With writeback enabled, Factor GPTQ saved another 1,100.6 MiB.
Together the two patches saved 1,290.6 MiB relative to upstream.
The four dense configurations produced identical tensors. The two Factor
GPTQ configurations also matched each other. In every case the
`.safetensors` files totaled 2,651,839,568 bytes.

## Reproducibility checks

For all four models, tensor hashes and per-article loss sums matched the
earlier Windows runs for each method. None of the 14 conversions fell back to
round-to-nearest.

| Experiment | Calibration forwards | Propagation forwards | Scoring forwards | Tokens scored |
| --- | ---: | ---: | ---: | ---: |
| Four models, 14 conversions and 8 reloads | 13,504 | 13,504 | 960 | 588,864 |
| Four additional writeback checks | 4,736 | 4,736 | 0 | 0 |

Calibration and propagation count subgraph calls. Scoring counts full
model calls. No run used backpropagation or Hessian-vector products.
A separate export check used four synthetic lines and one forward pass
to verify finite logits.

With the factor patch alone and with both patches, the
[GPTQ suite](../integrations/llmcompressor/README.md) passed 140 tests
and skipped 15 Intel XPU tests and one two-GPU NCCL test.
See the [two-process CPU checks](../integrations/llmcompressor/review.md).

## Single-layer benchmark

The [PyTorch example](../benchmarks/README.md) uses a synthetic
$128\times 1024$ weight matrix and fixed scales. With `rank=64` the
calibration statistics shrank from 4 MiB to 516 KiB.

| Measurement | Dense GPTQ | Factor GPTQ |
| --- | ---: | ---: |
| [CPU](../results/2026-12-19/linear-cpu.json) median time | 64.6 ms | 44.6 ms |
| [RTX 5090](../results/2026-12-19/linear-cuda.json) median time | 136.1 ms | 136.5 ms |
| Additional peak GPU memory | 24.65 MiB | 5.00 MiB |
| Relative squared output error on GPU | 0.00164 | 0.00112 |

Rounding to the nearest grid points gave a relative squared error of
0.01375 on the GPU. LLM Compressor uses different kernels and chooses
scales with its own observer.

## Earlier GPU benchmarks

The [five-GPU archive](../benchmarks/data/historical.json.gz) used earlier
versions of both patches and timed conversion from loading through saving.
Compare methods within a device. The hosts differed in CPU, storage,
drivers and operating system. Run `python benchmarks/replay.py --historical`
to recompute the tables.
