"""Measure a CPU-loaded model from loading through W4A16 export."""

import sys
from pathlib import Path

import torch
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

if len(sys.argv) not in (3, 4):
    raise SystemExit("usage: python datafree.py MODEL OUTPUT [ALLOCATOR_LIMIT_MIB]")

source, output = sys.argv[1:3]
if Path(output).exists():
    raise FileExistsError(output)
torch.manual_seed(20261127)
if len(sys.argv) == 4:
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(int(sys.argv[3]) * 2**20 / total)
torch.cuda.reset_peak_memory_stats()
model = AutoModelForCausalLM.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa"
).eval()
head = model.get_output_embeddings()
name = next(n for n, module in model.named_modules() if module is head)
oneshot(
    model=model,
    processor=AutoTokenizer.from_pretrained(source),
    recipe=QuantizationModifier(
        targets="Linear",
        ignore=[name],
        scheme="W4A16",
        weight_observer="memoryless_minmax",
    ),
    output_dir=output,
)
torch.cuda.synchronize()
print("allocated MiB", torch.cuda.max_memory_allocated() / 2**20)
print("reserved MiB", torch.cuda.max_memory_reserved() / 2**20)
