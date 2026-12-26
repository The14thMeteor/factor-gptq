# Last-word prediction with and without scale refitting

[Per-example scores](validation.json.gz) · [Checkpoint revisions](../lock.json) · [Results](../../../docs/results.md#last-word-prediction)

Use the two exports per model from the [conversion benchmark](../../../benchmarks/REFIT.md)
and the original BF16 model. The validation input is the [CIMeC LAMBADA
validation split](https://huggingface.co/datasets/cimec/lambada/tree/5953bd97664b64b95754f299b2309ecfbfbe81b9/plain_text).
The archive records the source file's revision, its SHA-256 digest and
zero-based row numbers. No calibration examples were drawn from this set.

For deduplication only, lowercase the text and remove non-alphanumeric
characters. Drop matches to earlier validation items or to the
[English OpenAI test set](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4/en/test).
This removes 11 of 4,869 rows. Split the original text at the last
space. Encode the full text and the prefix without special tokens.
All four tokenizers preserve the prefix on these 4,858 rows. The
remaining tokens, including the leading space, form the answer.

Sort by full token count, using input order for ties. Use right padding,
batches of 32, a causal mask, SDPA, temperature 1 and gold prefixes.
Score the 152 batches on GPU, with 162 additional batches in a separate
historical replay. Apply the output projection to the selected hidden states.
An answer is correct if every answer token ranks first. Ties go to
the lowest token ID. Compute forward KL from the original model to each
quantized model in FP32 on the BF16 logits. Average over answer positions,
then over examples. KL and correctness use the same contexts.

The columns of `rows` are the three correctness indicators (original,
Factor GPTQ, refitted Factor GPTQ) and the two mean KL values in nats.
The following NumPy replay also gives descriptive paired 95% percentile
intervals for the difference in accuracy, in percentage points. Run from
the repository root. The intervals are unadjusted for multiple comparisons.

```python
import gzip
import json

import numpy as np

with gzip.open("results/2026-12-21-refit/lambada/validation.json.gz") as f:
    data = json.load(f)

for name, model in data["models"].items():
    teacher, before, after, kl_before, kl_after = np.asarray(model["rows"]).T
    change = after - before
    rng = np.random.default_rng(20261221)
    means = []
    for _ in range(50):
        ix = rng.integers(len(change), size=(200, len(change)))
        means.extend(change[ix].mean(1) * 100)
    print(name, before.sum(), after.sum(), kl_before.mean(), kl_after.mean())
    print("gained", (change > 0).sum(), "lost", (change < 0).sum())
    print("net on original hits and misses", change @ teacher, change @ (1 - teacher))
    print("percentage points", change.mean() * 100, np.quantile(means, [0.025, 0.975]))
```
