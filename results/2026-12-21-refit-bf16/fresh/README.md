# Next-token prediction on 71 new articles

[Plan](../protocol.md) · [Sample size](../article-count.md) · [Windows and summary](index.json) · [Token scores](wiki.npz)

We used all 71 remaining articles long enough for a 512-token window.
The articles come from the WikiText-2 raw training split, disjoint from
the inputs used for calibration and earlier evaluations. This refers
to the experiments here. The model's pretraining data may overlap.

Each row in `index.json` gives the zero-based article start in the
[training file](../../../benchmarks/inputs.py), the token offset, and
the SHA-256 digest of the 512 token IDs as little-endian unsigned 32-bit
integers. An article starts at a stripped line beginning with `= `
and ending with ` =`, excluding lines starting with `= =`. Join the
original lines up to the next article with a newline. Use the
[Qwen2.5-7B tokenizer](../../../benchmarks/data/models.json) without
special tokens. The offset is drawn with
`random.Random(20261224 + start).randrange(len(ids) - 511)`.

Score in archive order at batch size two, with a final batch of one.
Use BF16 weights and logits, SDPA, the true prefix and no KV cache.
Compute log probabilities over the whole vocabulary in FP32 at
temperature one. For each method the archive has shape `(71, 511, 4)`.
Its columns give top-1 correctness, the logit of the target minus the
largest competing logit, negative log likelihood and forward KL from
the original model in nats. Ties go to the lowest token ID.

Run this check with NumPy from the repository root. The interval uses
10,000 paired bootstrap samples of whole articles. The final two counts
exclude positions where the original model was wrong. The last count
also excludes ties between the target and its strongest competitor.

```python
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path("results/2026-12-21-refit-bf16/fresh")
record = json.loads((root / "index.json").read_text())
path = root / "wiki.npz"
assert hashlib.sha256(path.read_bytes()).hexdigest() == record["archive_sha256"]
with np.load(path) as scores:
    before, after = scores["wide"], scores["inline"]
    original = scores["teacher"]
    for name, v in scores.items():
        assert v.shape == (len(record["rows"]), 511, 4)
        nll, kl = v[..., 2:].mean((0, 1), dtype=np.float64)
        print(name, int(v[..., 0].sum()), np.exp(nll), kl)

delta = (after[..., 2].astype(np.float64) - before[..., 2]).mean(1)
rng = np.random.default_rng(20261219)
sample = rng.choice(delta, (10000, len(delta))).mean(1)
print("ratio and upper bound", np.exp(delta.mean()), np.exp(np.quantile(sample, .95)))
lost = (original[..., 0] == 1) & (before[..., 0] == 1) & (after[..., 0] == 0)
lower = after[..., 3] < before[..., 3] - 1e-6
strict = (original[..., 1] > 0) & (before[..., 1] > 0) & (after[..., 1] < 0)
print("lost with lower KL", (lost & lower).sum(), (strict & lower).sum())
```
