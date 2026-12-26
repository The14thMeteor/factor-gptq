"""Export a local causal LM with the patched LLM Compressor and your own text."""

import argparse
import os
from itertools import islice
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="local Transformers checkpoint")
    p.add_argument(
        "text", type=Path, help="UTF-8 file with one calibration example per line"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--min-width", type=int, help="defaults to the model's intermediate_size"
    )
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--dense", action="store_true", help="use dense GPTQ as a control")
    p.add_argument(
        "--refit-scales",
        action="store_true",
        help="refit INT4 scales on factored layers before propagating their outputs",
    )
    placement = p.add_mutually_exclusive_group()
    placement.add_argument(
        "--low-vram",
        action="store_true",
        help="isolate the output layer and save on CPU",
    )
    placement.add_argument(
        "--standard-offload",
        action="store_true",
        help="load on CPU, use pinned staging and save through oneshot",
    )
    p.add_argument(
        "--one-module-at-a-time",
        action="store_true",
        help="quantize modules individually regardless of free GPU memory",
    )
    p.add_argument(
        "--allocator-limit-mib",
        type=int,
        metavar="MIB",
        help="cap the PyTorch CUDA allocator, excluding the CUDA context",
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("--out must be a new directory")
    if args.refit_scales and args.dense:
        p.error("--refit-scales requires Factor GPTQ, remove --dense")
    if args.rank <= 0 or (args.min_width is not None and args.min_width <= 0):
        p.error("rank and minimum width must be positive")

    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    import torch
    from factor_gptq.llmcompressor import quantize_model
    from llmcompressor.modifiers.gptq import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("this export example requires a BF16-capable CUDA GPU")
    if "hessian_rank" not in GPTQModifier.model_fields:
        p.error(
            "Install the patched LLM Compressor described in integrations/llmcompressor"
        )
    if args.refit_scales and "refit_scales" not in GPTQModifier.model_fields:
        p.error("update the Factor GPTQ patch to use --refit-scales")
    if args.allocator_limit_mib is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        limit = args.allocator_limit_mib * 2**20
        if not 0 < limit <= total:
            p.error(f"--allocator-limit-mib must be between 1 and {total // 2**20}")
        torch.cuda.set_per_process_memory_fraction(limit / total, 0)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with args.text.open(encoding="utf-8") as file:
        lines = islice((s.strip() for s in file if s.strip()), 32)
        samples = [
            dict(
                tokenizer(
                    s,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
            )
            for s in lines
        ]
    if not samples:
        p.error("provide at least one nonempty line")
    torch.manual_seed(20261127)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    if not (args.low_vram or args.standard_offload):
        model.to("cuda")
    head = model.get_output_embeddings()
    if head is None or head not in model.modules():
        p.error("expected a causal language model with an output head")
    # GPT-NeoX saves lm_head as embed_out. An ignore list can miss it on reload.
    layers = {
        name: layer.in_features
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and layer is not head
    }
    if not layers:
        p.error("no linear layers to quantize")
    options = {}
    if not args.dense:
        width = args.min_width or getattr(model.config, "intermediate_size", None)
        if not width:
            p.error("this model requires --min-width")
        cutoff = max(width, 2 * args.rank + 2)
        count = sum(n >= cutoff for n in layers.values())
        if not count:
            p.error("no eligible layers, check --rank and --min-width")
        print(f"Using rank {args.rank} on {count}/{len(layers)} linear layers")
        options = dict(
            hessian_rank=args.rank, hessian_min_width=width, hessian_seed=20261127
        )
    if args.one_module_at_a_time:
        options["batched_quantization"] = 1
    if args.refit_scales:
        options["refit_scales"] = True
    modifier = GPTQModifier(targets=list(layers), scheme="W4A16", **options)
    loader = torch.utils.data.DataLoader(samples, batch_size=None)
    quantize_model(
        model,
        tokenizer,
        modifier,
        loader,
        args.out,
        low_vram=args.low_vram,
        pin_weights=args.standard_offload,
    )


if __name__ == "__main__":
    main()
