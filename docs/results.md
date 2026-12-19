# Measured results

**Qwen3-4B used 1,050.1 MiB less peak GPU memory with the factor patch alone.**
On a GeForce RTX 5090, median warm calibration and quantization time fell
from 33.59 to 29.79 seconds. One of three paired visits was slower. These
measurements cover offline conversion. There was no inference benchmark.

## Current native patch

The [frozen replication](../benchmarks/PROTOCOL.md) used W4A16, G128, the
default `imatrix_mse` observer, rank 128 and one CUDA process. It selected
wide MLP projections by input width. All other targets used dense GPTQ.
The same patched checkout with the rank disabled supplied the control.
Both methods used 32 calibration windows of 256 tokens.

| Model | Input cutoff | Factored / packed | Peak MiB, dense → wide | Official PPL ratio [upper] | Reserved PPL ratio [upper] | Both pass |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Qwen3-4B](../results/2026-12-19/qwen3.json.gz) | 9,728 | 36 / 252 | 9,502.6 → 8,452.5 | 0.98894 [0.99441] | 0.99146 [0.99534] | Yes |
| [Qwen2.5-0.5B](../results/2026-12-19/qwen25.json.gz) | 4,864 | 24 / 168 | 1,396.1 → 1,105.5 | 0.99516 [1.00070] | 0.99685 [1.00016] | Yes |
| [SmolLM2-1.7B](../results/2026-12-19/smol.json.gz) | 8,192 | 24 / 168 | 4,519.6 → 3,800.9 | 0.98638 [0.99158] | 0.98509 [0.98891] | Yes |
| [Pythia-160m](../results/2026-12-19/pythia.json.gz) | 3,072 | 12 / 48 | 511.2 → 386.0 | 1.00668 [1.02540] | 1.01170 [1.02278] | **No** |

The ratio is wide divided by dense. A value below 1 indicates lower
perplexity. Brackets give the one-sided 95% paired article-bootstrap upper
bound. Both panels must be at most 1.01. Pythia fails even on the official
panel, where the point ratio by itself is below 1.01. Results are specific
to these checkpoints and reused evaluation windows.

### Qwen3-4B timing

| Calibration and quantization, seconds | Cold | Warm 1 | Warm 2 | Warm 3 | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 35.016 | 34.751 | 33.588 | 26.023 | 33.588 |
| Wide | 30.691 | 30.017 | 29.793 | 28.451 | 29.793 |

Each method had a separate compiler cache. The median changed by −11.3%.
Fresh processes shared their method's cache across visits. Hardware clocks
and other host activity were uncontrolled. Peak memory is the largest
PyTorch allocation high-water mark from loading through saving. Each of the
other three models had one cold conversion per method, so there is no warm
speed comparison for them.

The 14 conversions used 13,504 calibration and 13,504 propagation subgraph
forwards with zero RTN fallbacks. The eight native reloads used 960 model
forwards and 588,864 scored next tokens. There were no backward passes or
Hessian-vector products. The paired exports for each method matched the
corresponding older Windows experiment in tensor digests and per-article
loss sums. This is a port check on known data.

### Interaction with the writeback change

The [supplementary checks](../results/2026-12-19/controls.json) used
[6bb3b35](https://github.com/vllm-project/llm-compressor/commit/6bb3b356bc3e71237e5aa63653a4122aba69d22d)
and the separate [writeback change](https://github.com/vllm-project/llm-compressor/pull/3704)
at `38e2bdc`. All Qwen3-4B exports were 2,651,839,568 weight bytes.

| Checkout | Rank disabled, MiB | Rank 128 wide, MiB |
| --- | ---: | ---: |
| Upstream | 9,502.6 | — |
| Upstream + factor patch | 9,502.6 | 8,452.5 |
| Writeback only | 9,312.6 | — |
| Writeback + factor patch | 9,312.6 | 8,212.0 |

All four dense exports matched exactly at the logical tensor level. The
two wide exports matched each other. Relative to writeback alone the
incremental saving was 1,100.6 MiB. Relative to unmodified upstream the
combined saving was 1,290.6 MiB. The two changes affect overlapping tensor
lifetimes. Use the measured combinations directly.

These four supplemental conversions used shared caches and the same
Qwen3 inputs, omitting the three new options on checkouts without the
factor patch. They added 4,736 calibration and 4,736 propagation forwards.
Only memory and tensor equality are compared. No additional scoring was
needed. The separate example smoke test used four synthetic lines and a
single finite-logit check.

### Test coverage

The native GPTQ suite passed 140 tests on both patched checkouts, with
15 Intel XPU cases and one two-CUDA-device NCCL case skipped on each.
The distributed factor guard was also exercised on two CPU Gloo processes.
Adapting the dense GPU test literally to CPU failed because the upstream
helper defaults to `skip_cpu=True`. This occurred before and after the
patch. With `skip_cpu=False` in the diagnostic only, the weight, scale,
global scale and zero-point bytes agreed between processes and checkouts.
The shipped patch leaves that CPU behavior unchanged. No distributed
factor support is claimed.

## Single-layer reference

On the default synthetic 128 × 1,024 problem, rank 64 reduced the stored
statistics from 4 MiB to 516 KiB. Median warm time on [CPU](../results/2026-12-19/linear-cpu.json)
was 64.6 versus 44.6 ms. On [CUDA](../results/2026-12-19/linear-cuda.json)
it was 136.1 versus 136.5 ms, with 24.65 versus 5.00 MiB of incremental
peak allocation. The CUDA relative squared output errors were 0.00164
and 0.00112 compared with 0.01375 for nearest rounding. These are fixed-grid
PyTorch runs on one synthetic distribution. The native model code uses
different kernels and observer scales.

## Earlier multi-device measurements

Run `python benchmarks/replay.py --historical` for the archived five-device
measurements. Those compare an older upstream base, an earlier writeback
implementation and the older combined factor implementation. Their timing
includes loading and export. The measured savings on those versions must
not be attributed to the current factor patch alone. Hosts differed in CPU,
storage, drivers and OS. Compare methods within a device.
