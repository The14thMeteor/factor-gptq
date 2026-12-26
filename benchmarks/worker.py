"""One fresh process per conversion or evaluation. Invoked by model.py."""

import gzip
import hashlib
import importlib
import inspect
import json
import math
import sys
import time
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from factor_gptq.llmcompressor import quantize_model
from inputs import MODELS, digest

SEED = 20261127
LOAD = dict(local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")


def fingerprint(folder):
    """Hash logical tensors independently of file boundaries and key order."""
    hashes = {}
    for file in folder.glob("*.safetensors"):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in hashes:
                    raise ValueError(f"Duplicate tensor {key}")
                tensor = f.get_tensor(key)
                data = tensor.reshape(-1).view(torch.uint8).numpy()
                hashes[key] = [
                    f.get_slice(key).get_dtype(),
                    list(tensor.shape),
                    hashlib.sha256(data).hexdigest(),
                ]
    raw = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    packed = {
        k.removesuffix(".weight_packed") for k in hashes if k.endswith(".weight_packed")
    }
    return hashlib.sha256(raw).hexdigest(), packed


def peak_rss_bytes():
    """Process high-water mark including the host copies of offloaded weights."""
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size if sys.platform == "darwin" else size * 1024


def convert(
    name,
    source,
    method,
    train,
    output,
    *,
    low_vram=False,
    standard_offload=False,
    one_module_at_a_time=False,
):
    from llmcompressor.modeling.restructures import offload
    from llmcompressor.modifiers.gptq import GPTQModifier, base
    from llmcompressor.modifiers.utils.hooks import HooksMixin
    from llmcompressor.observers.imatrix import IMatrixMSEObserver
    from llmcompressor.pipelines.sequential.helpers import Subgraph
    from llmcompressor.transformers.compression import compressed_tensors_utils
    from llmcompressor.utils import helpers

    entry = importlib.import_module("llmcompressor.entrypoints.oneshot")
    spec = MODELS[name]
    native = method == "native"
    wide = method in ("wide", "refit")
    rank = 128 if wide or method == "all" else None
    cutoff = spec["width"] if wide else 1
    options = {}
    if not native:
        options = dict(hessian_rank=rank, hessian_seed=SEED, hessian_min_width=cutoff)
    if method == "refit":
        if "refit_scales" not in GPTQModifier.model_fields:
            raise ValueError("Update the Factor GPTQ patch to use --refit-scales")
        options["refit_scales"] = True
    if one_module_at_a_time:
        options["batched_quantization"] = 1
    recipe = GPTQModifier(
        targets="Linear",
        ignore=[spec["exclude"]],
        scheme="W4A16",
        **options,
    )
    loader = torch.utils.data.DataLoader(
        [
            dict(
                input_ids=torch.tensor(ids),
                attention_mask=torch.ones(len(ids), dtype=torch.long),
            )
            for ids in train
        ],
        batch_size=1,
        shuffle=False,
    )

    phases, routes, fallbacks = {}, {}, []
    batches = []
    calls = Counter()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(source, **LOAD).eval()
    if not (native or low_vram or standard_offload):
        model.to("cuda")
    names = {m: n for n, m in model.named_modules()}
    layers = {
        n
        for m, n in names.items()
        if isinstance(m, torch.nn.Linear) and n != spec["exclude"]
    }
    wanted = {
        n
        for n in layers
        if method == "all" or (wide and n.endswith("." + spec["wide"]))
    }

    def end_phase(label):
        nonlocal start
        torch.cuda.synchronize()
        now = time.perf_counter()
        phases[label] = dict(
            seconds=now - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        torch.cuda.reset_peak_memory_stats()
        start = now

    def after(label, fn):
        def wrapped(*args, **kwargs):
            end_phase(label)
            return fn(*args, **kwargs)

        return wrapped

    prepare, forward, finalize = (
        base.prepare_batch,
        Subgraph.forward,
        GPTQModifier.on_finalize,
    )

    def observe(batch, params, stats, counts):
        batches.append([names[layer] for layer in batch])
        for layer in batch:
            obs = layer.weight_observer
            if not isinstance(obs, IMatrixMSEObserver) or obs.args.group_size != 128:
                raise ValueError("Expected the default imatrix_mse observer with G128")
            routes[names[layer]] = not torch.is_tensor(stats[layer])
        return prepare(batch, params, stats, counts)

    def counted(*args, **kwargs):
        calls["propagate" if HooksMixin._HOOKS_DISABLED else "calibrate"] += 1
        return forward(*args, **kwargs)

    def finish(modifier, *args, **kwargs):
        fallbacks.extend(modifier._rtn_fallback_module_names)
        return finalize(modifier, *args, **kwargs)

    count_refits = nullcontext()
    if method == "refit":
        refit = base.refit_scales_

        def counted_refit(*args, **kwargs):
            calls["refit"] += 1
            return refit(*args, **kwargs)

        count_refits = patch.object(base, "refit_scales_", counted_refit)

    # Instrument only this benchmark process. Quantization uses the native modifier.
    end_phase("load")
    with (
        patch.object(
            entry.Oneshot,
            "apply_recipe_modifiers",
            after("setup", entry.Oneshot.apply_recipe_modifiers),
        ),
        patch.object(entry, "post_process", after("quantize", entry.post_process)),
        patch.object(base, "prepare_batch", observe),
        patch.object(Subgraph, "forward", counted),
        patch.object(GPTQModifier, "on_finalize", finish),
        count_refits,
    ):
        quantize_model(
            model,
            tokenizer,
            recipe,
            loader,
            output,
            low_vram=low_vram,
            pin_weights=standard_offload,
        )
    end_phase("export")
    host_peak = peak_rss_bytes()
    tensor_hash, packed = fingerprint(output)
    selected = {n for n, active in routes.items() if active}
    if not packed or set(routes) != layers or packed != layers or selected != wanted:
        raise ValueError("Packed modules or factor routing differ from the protocol")
    if wide and len(selected) != spec["layers"]:
        raise ValueError("The cutoff did not select exactly the wide projections")
    if method == "refit" and calls["refit"] != len(selected.difference(fallbacks)):
        raise ValueError("Expected exactly one refit per successful factored layer")
    module_dir = Path(inspect.getfile(GPTQModifier)).parent
    return dict(
        model=name,
        revision=spec["rev"],
        method=method,
        one_module_at_a_time=one_module_at_a_time,
        low_vram=low_vram,
        standard_offload=standard_offload,
        host_peak_bytes=host_peak,
        config_sha256=digest(output / "config.json"),
        driver_sha256=digest(Path(inspect.getfile(quantize_model))),
        offload_sha256=digest(Path(offload.__file__)),
        helpers_sha256=digest(Path(helpers.__file__)),
        export_sha256=digest(Path(compressed_tensors_utils.__file__)),
        rank=rank,
        min_width=cutoff,
        observer="imatrix_mse",
        seed=SEED,
        gpu=torch.cuda.get_device_name(),
        packages={
            k: version(k)
            for k in (
                "llmcompressor",
                "torch",
                "transformers",
                "compressed-tensors",
                "numpy",
            )
        },
        code={p.name: digest(p) for p in sorted(module_dir.glob("*.py"))},
        tensors=tensor_hash,
        packed=len(packed),
        factored=len(selected),
        batches=batches,
        fallbacks=fallbacks,
        weight_bytes=sum(p.stat().st_size for p in output.glob("*.safetensors")),
        phases=phases,
        calls=dict(calls),
    )


def _score_on_gpu(model, panels):
    raw = {"official": [], "reserved": []}
    for group in raw:
        for ids in panels[group]:
            x = torch.tensor([ids], device="cuda")
            logits = model(input_ids=x, use_cache=False).logits[0, :-1]
            loss = F.cross_entropy(logits.float(), x[0, 1:], reduction="none")
            raw[group].append(loss.cpu().tolist())
            del logits, loss
    return raw


def _score_by_layer(model, panels, device):
    """Process all articles per block, caching intermediate activations on CPU."""
    from compressed_tensors.offload import disable_offloading, set_onload_device
    from llmcompressor.args.dataset_arguments import DatasetArguments
    from llmcompressor.pipelines.cache import IntermediatesCache
    from llmcompressor.pipelines.sequential.helpers import (
        partition_subgraphs,
        trace_graph,
    )
    from llmcompressor.utils.pytorch.module import get_no_split_params

    set_onload_device(model, device)
    # Subgraphs bypass the first-forward decompression hook on the root model.
    model.hf_quantizer.compressor.decompress_model(model)
    model.config.use_cache = False

    raw = {"official": [], "reserved": []}
    samples = [(group, ids) for group in raw for ids in panels[group]]
    batches = [{"input_ids": torch.tensor([ids])} for _, ids in samples]
    targets = [*get_no_split_params(model), "lm_head"]
    graph, modules = trace_graph(
        model, batches[0], targets, DatasetArguments().tracing_ignore
    )
    blocks = partition_subgraphs(model, graph, modules)
    cache = IntermediatesCache.from_dataloader(batches, device)
    for block in blocks[:-1]:
        with disable_offloading():
            for i, inputs in enumerate(cache.iter_prefetch(list(block.input_names))):
                cache.update(i, block.forward(model, **inputs))
                cache.delete(i, block.consumed_names)

    head = blocks[-1]
    with disable_offloading():
        inputs = cache.iter_prefetch(list(head.input_names))
        for (group, ids), batch in zip(samples, inputs, strict=True):
            logits = head.forward(model, **batch).logits[0, :-1]
            labels = torch.tensor(ids[1:], device=device)
            # Limit FP32 loss buffers while the output head is on the GPU.
            loss = torch.cat(
                [
                    F.cross_entropy(z.float(), y, reduction="none")
                    for z, y in zip(logits.split(64), labels.split(64), strict=True)
                ]
            )
            raw[group].append(loss.cpu().tolist())
            del logits, loss
    return raw, len(blocks) * len(samples)


@torch.inference_mode()
def score(name, folder, panels, *, offload=False):
    checkpoint = folder / "export"
    ref = json.loads((folder / "cold.json").read_bytes())
    if fingerprint(checkpoint)[0] != ref["tensors"]:
        raise ValueError("Export changed before reload")
    opts = dict(LOAD)
    if name == "pythia":
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        # Transformers renames GPT-NeoX's embed_out during reload.
        if config.quantization_config["ignore"] == ["embed_out"]:
            config.quantization_config["ignore"] = ["lm_head"]
        opts["config"] = config
    device = "cpu" if offload else "cuda:0"
    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, device_map={"": device}, output_loading_info=True, **opts
    )
    if any(
        info.get(k)
        for k in ("mismatched_keys", "unexpected_keys", "missing_keys", "error_msgs")
    ):
        raise ValueError(f"Incomplete reload: {info}")
    if type(model.hf_quantizer).__name__ != "CompressedTensorsHfQuantizer":
        raise ValueError("Expected compressed-tensors reload")
    model.eval()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    if offload:
        raw, calls = _score_by_layer(model, panels, torch.device("cuda:0"))
    else:
        raw, calls = _score_on_gpu(model, panels), 0
    sums = {key: [math.fsum(row) for row in rows] for key, rows in raw.items()}
    elapsed = time.perf_counter() - start
    with gzip.open(folder / "token-nll.json.gz", "xt", encoding="utf-8") as f:
        json.dump(raw, f, allow_nan=False)
    return dict(
        tensors=ref["tensors"],
        offload_eval=offload,
        sums=sums,
        forwards=0 if offload else sum(map(len, raw.values())),
        subgraph_forwards=calls,
        seconds=elapsed,
        peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(),
        host_peak_bytes=peak_rss_bytes(),
    )


if __name__ == "__main__":
    name, source, root, method, visit = sys.argv[1:]
    folder = Path(root) / method
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    panels = json.loads((Path(root) / "inputs.json").read_bytes())
    protocol = json.loads((Path(root) / "protocol.json").read_bytes())
    if protocol.get("allocator_limit_mib") is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        limit = protocol["allocator_limit_mib"] * 2**20
        if not 0 < limit <= total:
            raise ValueError(
                f"Allocator limit must be between 1 and {total // 2**20} MiB"
            )
        torch.cuda.set_per_process_memory_fraction(limit / total, 0)
    if visit == "score":
        result = score(
            name, folder, panels, offload=protocol.get("offload_eval", False)
        )
    else:
        destination = (
            nullcontext(folder / "export")
            if visit == "cold"
            else TemporaryDirectory(dir=folder)
        )
        with destination as path:
            result = convert(
                name,
                Path(source),
                method,
                panels["calibration"],
                Path(path),
                low_vram=protocol["low_vram"],
                standard_offload=protocol.get("standard_offload", False),
                one_module_at_a_time=protocol.get("one_module_at_a_time", False),
            )
    with (folder / f"{visit}.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
