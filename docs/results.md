# Benchmark results

On an RTX 5090, Factor GPTQ reduced peak allocation during conversion
by 4.44 GiB on Qwen2.5-7B and 1.03 GiB on Qwen3-4B-Instruct-2507.
The absolute differences were nearly identical with and without CPU
offload.

## Weight placement

The [placement experiment](../benchmarks/OFFLOAD.md) compares the same
two algorithms with and without `--low-vram`. Both use the same W4A16
recipe, `imatrix_mse` observer and 32 calibration windows. The writeback
patch is absent. Only the MLP output projections use `rank=128`.
Memory figures are maxima across all conversion runs from loading through
export. Times are medians of three warm runs unless otherwise noted.

### Qwen2.5-7B

This model has 28 MLP output projections with 18,944 inputs each. The
other 168 quantized linear layers use dense GPTQ in both runs.

| Method | Peak GPU allocation | Peak GPU reservation | Peak host RSS | Calibration and quantization | Load through export |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CPU offload](../results/2026-12-20/qwen25-7b-offload.json.gz), dense GPTQ | 6,752.5 MiB | 8,426 MiB | 19.28 GiB | 56.18 s | 67.28 s |
| CPU offload, Factor GPTQ | 2,206.2 MiB | 4,174 MiB | 19.61 GiB | 38.93 s | 48.75 s |
| [GPU resident](../results/2026-12-20/qwen25-7b-resident.json.gz), dense GPTQ | 20,879.8 MiB | 23,088 MiB | 15.30 GiB | 52.79 s | 64.47 s |
| GPU resident, Factor GPTQ | 16,334.0 MiB | 17,828 MiB | 15.32 GiB | 32.11 s | 42.22 s |

With CPU offload, calibration and quantization took 54.09–57.98 s for
dense GPTQ and 38.61–39.86 s for Factor GPTQ. The median fell by 30.7%.
With weights on GPU, the corresponding ranges were 49.91–53.98 s and
31.88–36.56 s. The separate scoring process used 15.81 GiB of GPU memory
with the full model on GPU. [Layerwise scoring](#scoring-with-cpu-offload)
reduced this to 1.43 GiB.

For Factor GPTQ alone, offload saved another 13.80 GiB of GPU allocation,
increased peak host RSS by 4.29 GiB and added 6.82 s to the median
calibration and quantization time. We tested the two placements at
different times without controlling clock speeds.

### Qwen3-4B-Instruct-2507

| Qwen3-4B-Instruct-2507 | Peak GPU allocation | Peak GPU reservation | Peak host RSS | Calibration and quantization |
| --- | ---: | ---: | ---: | ---: |
| [GPU resident](../results/2026-12-20/qwen3-resident.json.gz), dense GPTQ | 9,502.6 MiB | 10,294 MiB | 8.38 GiB | 34.49 s |
| GPU resident, Factor GPTQ | 8,452.5 MiB | 8,970 MiB | 8.40 GiB | 31.14 s |
| [CPU offload](../results/2026-12-20/qwen3-offload.json.gz), dense GPTQ | 1,968.6 MiB | 3,718 MiB | 11.63 GiB | 35.05 s |
| CPU offload, Factor GPTQ | 918.6 MiB | 2,080 MiB | 11.97 GiB | 30.53 s |

The GPU-resident model already occupied 7,726.4 MiB after loading.
With offload, LLM Compressor moves weights to CUDA one subgraph at a time.
The output head runs separately from the last decoder block. The export
step checks for tied embeddings on CPU, avoiding another large GPU allocation.

[PyTorch's allocator](https://docs.pytorch.org/docs/main/notes/cuda.html#memory-management)
reserves memory for reuse. The reserved figure includes allocated memory.
The 918.6 MiB figure alone cannot predict the minimum GPU size. Host RSS
is the peak resident memory of the conversion process. The test machine
had a Ryzen 9 9950X3D and 64 GiB of RAM.

With Factor GPTQ, calibration and quantization took 29.73–34.13 s with
GPU-resident weights and 27.99–31.62 s with offload. The ranges overlap.
Including loading and saving, the corresponding medians were 36.64 s
and 34.39 s. Each placement used separate caches and ran at a different time.

Scoring reloaded the entire model on GPU in a separate process and used
about 9.1 GiB.

### Smaller models

The other three models ran once per method and placement. The table
shows peak allocated GPU memory during conversion.

| Model | Dense GPTQ on GPU | Factor GPTQ on GPU | Dense GPTQ with offload | Factor GPTQ with offload |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | [1,396.1 MiB](../results/2026-12-20/qwen25-resident.json.gz) | 1,105.5 MiB | [474.3 MiB](../results/2026-12-20/qwen25-offload.json.gz) | 294.6 MiB |
| SmolLM2-1.7B | [4,519.6 MiB](../results/2026-12-20/smol-resident.json.gz) | 3,800.9 MiB | [1,383.4 MiB](../results/2026-12-20/smol-offload.json.gz) | 664.7 MiB |
| Pythia-160m | [511.2 MiB](../results/2026-12-20/pythia-resident.json.gz) | 386.0 MiB | [209.2 MiB](../results/2026-12-20/pythia-offload.json.gz) | 107.9 MiB |

Across all five models, changing weight placement left the exported tensors,
model configuration and per-article loss sums unchanged for each method.
The [SHA-256 hashes of the complete weight files](../results/2026-12-20/checkpoint-files.json)
matched for all ten pairs before local deduplication. Dense GPTQ and Factor
GPTQ produce different weights. We compare their [perplexity](#perplexity) below.

### Allocator limits

On Qwen2.5-7B, we [capped PyTorch's allocator at 4 GiB](../results/2026-12-20/qwen25-7b-controls.json)
with CPU offload and no writeback patch. Dense GPTQ ran out of memory.
Factor GPTQ reserved 3,134 MiB and reproduced the unrestricted export.
Each method ran once on the RTX 5090. The cap excludes allocations
outside PyTorch, so this does not establish a minimum GPU capacity.

#### Qwen3-4B

Starting Factor GPTQ on CPU with the ordinary sequential pipeline still
used 1,653.8 MiB during quantization and 1,886.9 MiB during export. In
the [diagnostic runs](../results/2026-12-20/memory-checks.json), separating
the output head and saving from CPU brought those peaks to 918.6 and
32.0 MiB. Processing just one linear layer per GPTQ batch reduced the
peak further but changed the exported weights. We kept automatic batching.

We also [limited the PyTorch allocator](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)
on the same RTX 5090. With a 1,280 MiB limit and
`PYTORCH_ALLOC_CONF=max_split_size_mb:128`, Factor GPTQ finished three
times and reserved 1,270 MiB each time. Dense GPTQ ran out of memory.
At the same limit, split sizes of 192, 256 and 512 MiB also failed for
Factor GPTQ.

With the [writeback patch](#writeback-optimization), a 1,024 MiB limit
and `max_split_size_mb:512`, Factor GPTQ finished three times with a
reservation of 1,014 MiB. All three exports matched the unrestricted
checkpoint. Dense GPTQ ran out of memory with the same settings. These
limits apply only to PyTorch's allocator on the test machine.

### Dedicated GPU memory on Windows

We repeated the [7B benchmark](../benchmarks/README.md#scoring-with-cpu-offload)
with `--low-vram --offload-eval`. We sampled the Windows GPU Process
Memory counter for each worker, including memory outside PyTorch's
allocator. The table gives the highest reading in each run. The median
interval was 62 ms, so a short peak could fall between samples.

| Qwen2.5-7B conversion | Allocator limit | PyTorch allocated | PyTorch reserved | Windows dedicated |
| --- | ---: | ---: | ---: | ---: |
| Dense GPTQ | Default | 6,752.5 MiB | 8,426 MiB | 9,087 MiB |
| Factor GPTQ | Default | 2,206.2 MiB | 4,174 MiB | 4,837 MiB |
| Dense GPTQ + writeback | Default | 6,234.5 MiB | 6,574 MiB | 7,235 MiB |
| Factor GPTQ + writeback | Default | 1,654.8 MiB | 3,692 MiB | 4,355 MiB |
| Factor GPTQ | 4,096 MiB | 2,206.2 MiB | 3,134 MiB | 3,797 MiB |
| Factor GPTQ | 3,072 MiB | 2,205.7 MiB | 2,874 MiB | 3,537 MiB |
| Factor GPTQ + writeback | 3,072 MiB | 1,654.8 MiB | 2,652 MiB | 3,315 MiB |

With the default allocator and no writeback patch, Factor GPTQ saved
4.15 GiB of dedicated memory in the sampled peaks. For these 256-token
windows, a [3,072 MiB allocator limit](../integrations/llmcompressor/README.md#limiting-the-cuda-allocator)
saved another 1.27 GiB by reducing the allocator's reserve. Each row
matched the original tensors and config for its method. The two scoring
processes each peaked at 2,578 MiB of dedicated GPU memory.

The [raw samples and conversion records](../results/2026-12-20/windows-memory.json.gz)
come from one RTX 5090. Other applications and the display can also use
GPU memory. These measurements do not establish a minimum card size.

We also [tested the export example](../results/2026-12-20/example-allocator.json.gz)
with 32 lines of text. Decoding the calibration windows, normalizing
whitespace and tokenizing again gave 247–256 tokens per line. With a
3,072 MiB limit, Factor GPTQ failed to allocate 482 MiB in the first
decoder block. It finished at 4,096 MiB and, with the writeback patch,
at 3,072 MiB. All seven files from each successful export matched the
uncapped export for the same text. We did not score these additional
exports.

## RTX 3080

We quantized and scored Qwen2.5-7B on a 10 GB RTX 3080 with as little
as **3,070 MiB free** at launch.
A second process held a CUDA allocation from before model loading until
after scoring. The card had 9,876 MiB free before that allocation.
This tests a memory budget on Ampere. A physical 4 GB card may have
different driver overhead and BF16 support.

We calibrated on 32 windows of 256 tokens. With `--low-vram`,
`--offload-eval` and `--factor-only`, the benchmark packed all 196
target layers without falling back to round-to-nearest. It wrote the
checkpoint, verified the tensor hashes in a fresh process and scored
all 73,608 predictions from 120 windows. We used the factor patch alone
and the default PyTorch allocator.

| Free at launch | Phase | PyTorch allocated | PyTorch reserved | Additional GPU memory | Peak worker RSS |
| ---: | --- | ---: | ---: | ---: | ---: |
| [4,094 MiB](../results/2026-12-21/factor-4096.json.gz) | Load through export | 2,180.8 MiB | 2,894 MiB | 3,207.1 MiB | 13.19 GiB |
| 4,094 MiB | Reload and score | 1,441.4 MiB | 1,992 MiB | 2,285.1 MiB | 19.91 GiB |
| [3,070 MiB](../results/2026-12-21/factor-3072.json.gz) | Load through export | 1,590.2 MiB | 2,366 MiB | 2,679.1 MiB | 13.19 GiB |
| 3,070 MiB | Reload and score | 1,441.4 MiB | 1,992 MiB | 2,285.1 MiB | 19.85 GiB |

We sampled device-wide free memory with NVML about every 20 ms.
The additional GPU memory is the largest observed drop from the initial
free memory. Samples can miss short peaks. The scoring worker resets
PyTorch's peak counters after reload. NVML also covers the reload.
The Linux instance had a 40 GiB host memory limit.

With 3,070 MiB free, the benchmark took 176.35 s from launch to exit.
Loading through export took 46.07 s. Scoring took 42.49 s after reload.
The remaining time includes input verification, worker startup, checkpoint
hashing and reload. The run made 960 subgraph calls for calibration,
960 for propagation and 3,600 for scoring.

With 4,094 MiB available, dense GPTQ ran out of memory in the
first decoder block. During calibration, the matrix product for
`down_proj` needed a 1.34 GiB temporary and only 1.30 GiB was free.
This result applies to the [pinned implementation](../integrations/llmcompressor/README.md)
and its default batching.

With [the full card available](../results/2026-12-21/paired-full.json.gz),
both methods finished. The sampled conversion peaks were 8,762 MiB
for dense GPTQ and 4,250 MiB for Factor GPTQ. The automatic batch
planner grouped `gate_proj` and `up_proj` together in all 28 blocks
with the full card available, in one block with 4,094 MiB free and in
none with 3,070 MiB free. All seven exported files and all 73,608 token
losses matched across the three Factor GPTQ runs.

We repeated the [full-card comparison](../results/2026-12-21/paired-warm.json.gz)
with one cold and three warm conversions per method, alternating the order.
The table gives medians and ranges for the three warm conversions.
Calibration and quantization took 56.6% less time with Factor GPTQ.

| Phase | Dense GPTQ | Factor GPTQ |
| --- | ---: | ---: |
| Calibration and quantization | 94.26 s (93.86–94.39) | 40.95 s (40.93–41.17) |
| Load through export | 98.60 s (98.19–99.06) | 45.72 s (44.75–45.85) |

Both timings exclude checkpoint verification, reload and scoring.
Peak GPU allocation in each warm conversion was 6,728.6 MiB for dense
GPTQ and 2,181.8 MiB for Factor GPTQ.

| WikiText-2 panel | Dense PPL | Factor PPL | Ratio | One-sided 95% upper bound |
| --- | ---: | ---: | ---: | ---: |
| Official | 8.25649 | 8.21003 | 0.99437 | 0.99814 |
| Reserved | 9.15440 | 9.04876 | 0.98846 | 0.99188 |

The RTX 3080 and RTX 5090 produced different quantized tensors.
Each [paired comparison](#perplexity) uses a dense baseline from
the same GPU.

### Writeback and the output layer

We repeated the conversion with the separate [writeback
patch](#writeback-optimization). It reduced peak allocation, but the
allocator retained more memory. The sampled device peak rose in both
cases. All runs used the same checkpoint and calibration windows.

| Free at launch | Change to Factor GPTQ | PyTorch allocated | PyTorch reserved | Additional GPU memory |
| ---: | --- | ---: | ---: | ---: |
| 4,094 MiB | [Writeback](../results/2026-12-21/writeback-4096.json.gz) | 1,629.4 MiB | 3,452 MiB | 3,765.1 MiB |
| 3,070 MiB | [Writeback](../results/2026-12-21/writeback-3072.json.gz) | 1,315.1 MiB | 2,676 MiB | 2,989.1 MiB |
| 3,070 MiB | [Writeback and output layer on CPU during calibration](../results/2026-12-21/head-3072.json.gz) | 1,315.1 MiB | 1,636 MiB | 1,949.1 MiB |

The last row is an exploratory check. During calibration, LLM Compressor
uses a [shape-only forward pass](https://github.com/vllm-project/llm-compressor/blob/6bb3b356bc3e71237e5aa63653a4122aba69d22d/src/llmcompressor/utils/helpers.py#L221-L251)
for the output projection. Our recipe leaves this layer unquantized.
Keeping its 152,064 × 3,584 BF16 weight on CPU saved 1,040 MiB at the
sampled peak. Scoring still used the output layer on GPU and peaked at
2,285.1 MiB.

We [repeated the change](../results/2026-12-21/head-full.json.gz) on the
unrestricted card without the writeback patch. The sampled conversion
peak fell by the same amount, from 4,250 to 3,210 MiB. Peak PyTorch
allocation stayed at 2,181.8 MiB. Both output-layer experiments preserved
all seven files and every token loss. We have only tested this change
with an untied, unquantized output projection.

![Sampled memory during conversion with writeback. Keeping the output layer on CPU removes the 1,040 MiB increase at 47 seconds.](../results/2026-12-21/output-head.svg)

### Variable-length calibration

We also ran the [export example](../examples/compress.py) on 32 lines
of text, each 247–256 tokens long. Both memory budgets worked without
the writeback patch. The two exports had different weights. We reloaded
each with 3,070 MiB free and scored the same 120 windows.

| Free at export | Additional GPU memory | Official PPL | Reserved PPL |
| ---: | ---: | ---: | ---: |
| 4,094 MiB | 3,491.1 MiB | 8.23875 | 9.09869 |
| 3,070 MiB | 2,693.1 MiB | 8.23056 | 9.09461 |

Perplexity differed by less than 0.1% on each panel, even though
73,604 of 73,608 token losses changed. Both exports used the same text.
Its token IDs differ from the fixed windows used above.

LLM Compressor [groups compatible modules](https://github.com/vllm-project/llm-compressor/blob/6bb3b356bc3e71237e5aa63653a4122aba69d22d/src/llmcompressor/modifiers/gptq/helpers.py)
according to available memory. It quantized `k_proj` and `v_proj` together
in 28 blocks with 4,094 MiB free and in four blocks with 3,070 MiB free.
The first difference was in `model.layers.17.self_attn.v_proj`.
Only 18 of its 1,835,008 four-bit weights changed. All seven projections
in each of the next ten blocks had different packed weights.

With 4,094 MiB free, splitting just that K/V pair reproduced the change
in `v_proj`, a layer that uses dense GPTQ. Later layers still differed.
Replaying all 191 batches from the 3,070 MiB run reproduced all seven
exported files. This isolates the effect of module grouping on this example.

For a simpler control we set `batched_quantization=1` at both budgets.
The files matched across budgets. The weights also matched the original
3,070 MiB run. Only `recipe.yaml` differed from that run. The
[export example](../integrations/llmcompressor/README.md#module-batching)
exposes this setting as `--one-module-at-a-time`.

[Reproduction commands and memory traces](../results/2026-12-21/README.md)

## Original GPU-resident benchmark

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
| Qwen2.5-7B | 0.99335 | 0.99683 | 0.98833 | 0.99134 | Pass |
| Qwen3-4B-Instruct-2507 | 0.98894 | 0.99441 | 0.99146 | 0.99534 | Pass |
| Qwen2.5-0.5B | 0.99516 | 1.00070 | 0.99685 | 1.00016 | Pass |
| SmolLM2-1.7B | 0.98638 | 0.99158 | 0.98509 | 0.98891 | Pass |
| Pythia-160m | 1.00668 | 1.02540 | 1.01170 | 1.02278 | **Fail** |

Pythia-160m missed the threshold on both sets. On `official` the point
estimate was below 1.01, but the upper bound reached 1.02540.

### Scoring with CPU offload

We [rescored each of the ten checkpoints](../results/2026-12-20/scoring.json.gz)
from the CPU-offloaded conversions. The original scorer kept the model on GPU.
The first offload implementation (`43bdcc0`) transferred weights for every
article. [`--offload-eval`](../benchmarks/README.md#scoring-with-cpu-offload)
now runs each block on all 120 articles before loading the next block.
It keeps intermediate activations on CPU and computes cross-entropy in
chunks of 64 tokens.

Both offload implementations reproduced all 736,080 token losses, the
article sums and the confidence bounds, including both Pythia failures.
Each used a 4 GiB PyTorch allocator limit on the RTX 5090. The table covers
the five Factor GPTQ exports. Each time comes from a single scoring run,
including decompression and excluding checkpoint loading.

| Model | Allocated, resident | Allocated, layerwise | Reserved, layerwise | Resident | Offload per article | Layerwise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 16,189.5 MiB | 1,465.3 MiB | 1,992 MiB | 14.16 s | 215.34 s | 34.39 s |
| Qwen3-4B-Instruct-2507 | 9,292.9 MiB | 1,160.9 MiB | 1,320 MiB | 8.84 s | 132.68 s | 34.36 s |
| Qwen2.5-0.5B | 2,469.6 MiB | 668.2 MiB | 890 MiB | 18.32 s | 39.64 s | 24.60 s |
| SmolLM2-1.7B | 3,800.3 MiB | 356.0 MiB | 432 MiB | 15.55 s | 72.33 s | 24.98 s |
| Pythia-160m | 839.2 MiB | 233.3 MiB | 298 MiB | 10.50 s | 22.48 s | 19.09 s |

The 7B process used up to 16.44 GiB of host memory during layerwise
evaluation. On Qwen3-4B, scoring required more GPU memory than the
918.6 MiB used during conversion.

## Original Qwen3-4B timings

The [2026-12-19 runs](../results/2026-12-19/qwen3.json.gz) used the
original driver. Timing starts when LLM Compressor applies the recipe
and stops before export. Each run starts a fresh process. The two
methods have separate compiler caches and alternate execution order.

| Method | Cold | Warm 1 | Warm 2 | Warm 3 | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense GPTQ | 35.016 s | 34.751 s | 33.588 s | 26.023 s | 33.588 s |
| Factor GPTQ | 30.691 s | 30.017 s | 29.793 s | 28.451 s | 29.793 s |

Factor GPTQ was faster in two of three warm runs, with an 11.3% lower
median. We did not control GPU clocks or background activity.
The other three models in the original study ran once per method, cold.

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

We repeated the [two combined-patch runs](../results/2026-12-20/writeback.json)
with `--low-vram`. Peak allocation fell from 1,968.6 to 1,778.4 MiB for
dense GPTQ and from 918.6 to 781.5 MiB for Factor GPTQ. The allocator
reserved up to 2,992 and 1,734 MiB, respectively. For each method, the
exported tensors and configuration matched the run without writeback.

In [two Qwen2.5-7B conversions](../results/2026-12-20/qwen25-7b-controls.json)
with CPU offload, writeback reduced peak allocation to 6,234.5 MiB
for dense GPTQ and 1,654.8 MiB for Factor GPTQ. The allocator reserved
6,574 and 3,692 MiB, respectively. Each method ran once and matched
its original export.
See the [patch instructions](../integrations/llmcompressor/README.md#optional-writeback-patch).

## Reproducibility checks

The original four models reproduced the earlier Windows runs for
each method. The Qwen2.5-7B runs use the same protocol with the wider
projection cutoff. No conversion in the table fell back to round-to-nearest.

| Experiment | Calibration forwards | Propagation forwards | Scoring forwards | Tokens scored |
| --- | ---: | ---: | ---: | ---: |
| Original benchmark, 14 conversions and 8 reloads | 13,504 | 13,504 | 960 | 588,864 |
| Four additional writeback checks | 4,736 | 4,736 | 0 | 0 |
| GPU-resident repeat, 14 conversions and 8 reloads | 13,504 | 13,504 | 960 | 588,864 |
| CPU offload, 14 conversions and 8 reloads | 13,952 | 13,952 | 960 | 588,864 |
| Two writeback checks with CPU offload | 2,432 | 2,432 | 0 | 0 |
| Qwen2.5-7B on GPU, 8 conversions and 2 reloads | 7,424 | 7,424 | 240 | 147,216 |
| Qwen2.5-7B with CPU offload, 8 conversions and 2 reloads | 7,680 | 7,680 | 240 | 147,216 |
| Two Qwen2.5-7B writeback checks with CPU offload | 1,920 | 1,920 | 0 | 0 |
| Scoring with transfers per article, 10 reloads | 0 | 0 | 1,200 | 736,080 |
| Layerwise scoring, 10 reloads | 0 | 0 | 32,160 subgraph calls | 736,080 |
| Windows memory measurements, 7 conversions and 2 reloads | 6,720 | 6,720 | 7,200 subgraph calls | 147,216 |
| 7B text example, 3 conversions and 1 failed attempt | 2,944 | 2,912 | 0 | 0 |

The table excludes the earlier allocator probes and the 0.5B example below.
Calibration and propagation count subgraph calls. With CPU offload, the
separate output head adds 32 calls of each kind per conversion.
Scoring counts full model calls except for layerwise scoring, which
executes one subgraph per article at a time. No run used backpropagation
or Hessian-vector products.

Separately, we ran [compress.py](../examples/compress.py) on Qwen2.5-0.5B
with four synthetic calibration lines. Both placements produced identical
tensors, configuration, recipe and tokenizer files. Reloading the offloaded
export produced finite logits in one forward pass.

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

### Wider layers

The [single-layer runs](../results/2026-12-20/layers.json.gz) used 2,560
output rows and `rank=128`. We measured additional GPU allocation above
the weights and activations already on the device. Each cell gives the
maximum over four runs, including warm-up.

| Input width | Weight dtype | Dense GPTQ | Factor GPTQ | Difference | Relative squared error, dense / factor |
| --- | --- | ---: | ---: | ---: | ---: |
| 9,728 | BF16 | 1,206.7 MiB | 149.7 MiB | 1.03 GiB | 0.001046 / 0.000905 |
| 9,728 | FP32 | 1,205.7 MiB | 148.7 MiB | 1.03 GiB | 0.001048 / 0.000904 |
| 16,384 | FP32 | 3,273.5 MiB | 247.1 MiB | 2.96 GiB | 0.000986 / 0.000890 |
| 24,576 | FP32 | 7,214.3 MiB | 367.8 MiB | 6.69 GiB | 0.000943 / 0.000875 |

Commit `e8d149b` reduces temporary copies when computing group scales
and packing weights. For the BF16 layer, peak allocation with Factor GPTQ
fell from 292.5 to 149.7 MiB. Dense GPTQ now releases the original
Hessian after reordering its columns and rows.

The final dense solver (`c008600`) also reuses the reordered matrix
for both Cholesky factorizations and the inverse. Reusing a row-major
matrix changed 1,304 packed bytes at width 9,728 in a separate random
test. Keeping the column-major layout of the original Cholesky factors
reproduced the original bytes. In the table above, both methods matched
their respective packed weights and scales from `879c7fc` on every run.

At width 9,728, separate BF16 runs of Factor GPTQ took 1.36 s before
`e8d149b` and 1.62 s after it, using warm medians. To check that difference,
we alternated the two versions in one process for ten pairs per case
after a warm-up pair. Median Factor GPTQ times were 1.348 and 1.358 s
for BF16, and 1.808 and 1.818 s for FP32. The timing ranges overlapped
in both cases.

The synthetic inputs share a 32-dimensional basis, which favors a
low-rank approximation. Use the full-model tests above to assess
perplexity and LLM Compressor memory use.

## Earlier GPU benchmarks

The [five-GPU archive](../benchmarks/data/historical.json.gz) used earlier
versions of both patches and timed conversion from loading through saving.
Compare methods within a device. The hosts differed in CPU, storage,
drivers and operating system. Run `python benchmarks/replay.py --historical`
to recompute the tables.
