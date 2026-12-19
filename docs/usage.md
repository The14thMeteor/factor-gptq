# One layer

`quantize(weight, inputs, *, rank=128, group_size=128, block_size=128,
damping=0.01, seed=0, act_order=True)` returns a `QuantizedWeight`.

Collect the inputs to a single linear layer. A tensor may have any number of
leading dimensions. The last dimension must equal the number of input features.
For padded batches, filter rows before accumulation. For example, if
`hidden` is shaped `[batch, tokens, width]` and `mask` is shaped `[batch, tokens]`,
use `hidden[mask.bool()]`. An iterable of such tensors is consumed once.
The solver does not recompute downstream activations. Use the
[model example](../examples/compress.py) for sequential layer calibration.

```python
from dataclasses import asdict

import torch
from factor_gptq import QuantizedWeight, quantize

layer = torch.nn.Linear(513, 16)
x = torch.randn(8, 64, 513)
mask = torch.ones(8, 64, dtype=torch.bool)
mask[:, -4:] = False
q = quantize(layer.weight, x[mask], rank=32, group_size=128)
torch.save(asdict(q), "weight.pt")
restored = QuantizedWeight(**torch.load("weight.pt", weights_only=True, map_location="cpu"))
y = torch.nn.functional.linear(x, restored.dequantize(layer.weight.dtype), layer.bias)
```

The stored fields are `packed` (uint8), `scales` (FP32), `in_features`,
`group_size` and `used_rtn`. The packed byte at column index `j` stores
columns `2j` and `2j+1` as two's-complement nibbles. If the width is odd,
the last high nibble is zero. Scales stay in the original column order,
even with activation ordering. Each row and group uses `max(abs(weight)) / 7`
with scale 1 for a zero group. Round to nearest and clamp to [−8, 7].
The final group and block may be shorter. The bias is unchanged.

For `m` rows, width `n` and group size `g`, the tensor payload in bytes
is `m * ceil(n / 2) + 4 * m * ceil(n / g)`. Dequantizing creates a
floating-point tensor. This reference does not implement a fused inference
kernel. The native integration uses its own observer and file format.

Use `rank=None` for the dense control with the same fixed grid. Compare
both on a separate evaluation set. If `used_rtn` is true, inspect the
calibration data for empty or singular inputs. See [algorithm notes](algorithm.md).
