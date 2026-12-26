# Quantizing a linear layer

`quantize` takes a floating-point weight matrix of shape
`[out_features, in_features]` and the layer's input activations.
It returns a `QuantizedWeight` and leaves the original tensors unchanged.

## Calibration

Pass a floating-point tensor of shape `[..., in_features]` with padding
removed. Here `x[mask]` selects 480 valid rows from eight sequences.

```python
import torch
from factor_gptq import quantize

torch.manual_seed(7)
layer = torch.nn.Linear(513, 16)
x = torch.randn(8, 64, 513)
mask = torch.ones(8, 64, dtype=torch.bool)
mask[:, -4:] = False

q = quantize(layer.weight, x[mask], rank=32)
weight = q.dequantize(layer.weight.dtype)
y = torch.nn.functional.linear(x, weight, layer.bias)
```

You can also pass an iterable of batches. `quantize` reads it once.
For bitwise comparisons, keep the batch boundaries fixed. Changing them
can alter FP32 sums, column order and rounding decisions.

## Options

| Keyword | Default | Effect |
| --- | ---: | --- |
| `rank` | `128` | Projection width. `None` or `in_features <= 2 * rank + 1` selects dense GPTQ. |
| `group_size` | `128` | Consecutive weights per scale in each row. |
| `block_size` | `128` | Columns per GPTQ update block. |
| `damping` | `0.01` | Fraction of the mean Hessian diagonal added to each diagonal entry. |
| `seed` | `0` | Seed for the random projection. |
| `act_order` | `True` | Visit columns in descending order of the Hessian diagonal. |
| `refit_scales` | `False` | Adjust group scales after rounding each factored layer. Requires a positive `rank`. |

Groups follow the original column order even with `act_order=True`.
The last group or block may be shorter. For a dense baseline, use
`rank=None` on the same calibration inputs and compare on held-out data.

`q.used_rtn` indicates a fallback to round-to-nearest without error
compensation. This occurs for empty or all-zero inputs or when
[factorization fails](algorithm.md).

## Refitting group scales

```python
q = quantize(layer.weight, x[mask], rank=32, refit_scales=True)
```

The [fit](algorithm.md#refitting-group-scales) keeps the INT4 codes
fixed and adjusts all scales in a row together. It reads the layer's
existing statistics before releasing them. Dense layers selected by
width and RTN fallbacks keep their initial scales. Passing both
`rank=None` and `refit_scales=True` raises `ValueError`.

For BF16 and FP16 weights, the fit also checks
the error after rounding the dequantized weights to that dtype.

In sequential calibration, later layers see the revised outputs. Their
codes may change. Check [held-out results](results.md#scale-refitting)
for the model and task you care about.

## Saving and loading weights

```python
from dataclasses import asdict

from factor_gptq import QuantizedWeight

torch.save(asdict(q), "weight.pt")
data = torch.load("weight.pt", weights_only=True, map_location="cpu")
restored = QuantizedWeight(**data)
```

`dequantize()` returns FP32 weights by default. Save the bias separately.
For sequential calibration and export in `compressed-tensors` format,
use the [LLM Compressor integration](../integrations/llmcompressor/README.md).

## INT4 layout

Each row starts with one FP32 scale per group, `max(abs(weight)) / 7` on
the original group or 1 for all zeros. Divide the corrected weight by the
scale, round to the nearest integer (ties to even) and clamp to $[-8,7]$.

`packed` stores two signed four-bit codes per byte in two's complement.
Column `2j` occupies the low four bits of byte `j` and column `2j + 1`
the high four bits. For an odd input width the unused high bits are zero.

For $m$ rows, $n$ input features and group size $g$, `packed` and `scales`
together occupy $m\lceil n/2\rceil + 4m\lceil n/g\rceil$ bytes.
The remaining fields are `in_features`, `group_size` and `used_rtn`.
