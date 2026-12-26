"""Compare GPTQ variants on one pinned model."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

from inputs import DATA, MODELS, digest, prepare
from metrics import compare, perplexities

HERE = Path(__file__).resolve().parent


def run_worker(root, name, source, method, visit):
    folder = root / method
    cache = folder / "cache"
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        USE_HUB_KERNELS="NO",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        CUDA_CACHE_PATH=str(cache / "cuda"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        TORCH_EXTENSIONS_DIR=str(cache / "ext"),
    )
    log = folder / f"{visit}.log"
    cmd = [
        sys.executable,
        str(HERE / "worker.py"),
        name,
        str(source),
        str(root),
        method,
        visit,
    ]
    print(f"{name} {method} {visit}", flush=True)
    with log.open("xb") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"Worker failed. See {log}")
    return json.loads((folder / f"{visit}.json").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--model-dir", type=Path, help="local pinned snapshot")
    parser.add_argument("--corpus-dir", type=Path, help="parent of wikitext-2-raw-v1/")
    parser.add_argument(
        "--download", action="store_true", help="fetch pinned public inputs"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="new directory for this experiment"
    )
    parser.add_argument(
        "--warm-runs", type=int, default=0, help="per method after the first export"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--all-layers", action="store_true", help="add the all-layer ablation"
    )
    selection.add_argument(
        "--factor-only", action="store_true", help="skip the dense GPTQ baseline"
    )
    selection.add_argument(
        "--refit-scales",
        action="store_true",
        help="compare wide-layer Factor GPTQ with and without scale refitting",
    )
    selection.add_argument(
        "--native-gptq",
        action="store_true",
        help="run LLM Compressor's own sequential GPTQ on a CPU-loaded model",
    )
    placement = parser.add_mutually_exclusive_group()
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
    parser.add_argument(
        "--offload-eval", action="store_true", help="offload weights during scoring"
    )
    parser.add_argument(
        "--one-module-at-a-time",
        action="store_true",
        help="disable memory-dependent GPTQ batching",
    )
    parser.add_argument(
        "--allocator-limit-mib",
        type=int,
        help="cap each conversion and scoring process's CUDA allocator, in MiB",
    )
    args = parser.parse_args()
    if args.allocator_limit_mib is not None and args.allocator_limit_mib < 1:
        parser.error("--allocator-limit-mib must be positive")
    if args.native_gptq and args.low_vram:
        parser.error("--native-gptq already loads on CPU and uses the native export")
    if args.warm_runs < 0:
        parser.error("--warm-runs must be nonnegative")
    root = args.out.resolve()
    source = (args.model_dir or root.parent / "inputs" / args.model).resolve()
    corpus = (args.corpus_dir or root.parent / "inputs" / "corpus").resolve()
    if root.exists():
        parser.error("use a new output directory")
    if not args.download and not (source.is_dir() and corpus.is_dir()):
        parser.error("supply both local input directories or use --download")
    inputs = prepare(args.model, source, corpus, args.download)
    root.mkdir(parents=True)
    (root / "inputs.json").write_text(json.dumps(inputs))
    methods = ["dense", "wide"]
    if args.factor_only:
        methods = ["wide"]
    elif args.refit_scales:
        methods = ["wide", "refit"]
    elif args.native_gptq:
        methods = ["native"]
    elif args.all_layers:
        methods.append("all")
    protocol = [
        HERE / n
        for n in ("worker.py", "model.py", "inputs.py", "metrics.py", "PROTOCOL.md")
    ]
    protocol += [DATA / "windows.json.gz", DATA / "models.json"]
    protocol.append(HERE.parent / "src" / "factor_gptq" / "llmcompressor.py")
    protocol.append(HERE / "OFFLOAD.md")
    if args.refit_scales:
        protocol.append(HERE / "REFIT.md")
    record = dict(
        model=args.model,
        system=platform.system(),
        python=platform.python_version(),
        inputs=digest(root / "inputs.json"),
        files={f.name: digest(f) for f in protocol},
        methods=methods,
        warm_runs=args.warm_runs,
        low_vram=args.low_vram,
        standard_offload=args.standard_offload,
        offload_eval=args.offload_eval,
        one_module_at_a_time=args.one_module_at_a_time,
        allocator_limit_mib=args.allocator_limit_mib,
        allocator_config=os.getenv("PYTORCH_ALLOC_CONF")
        or os.getenv("PYTORCH_CUDA_ALLOC_CONF"),
    )
    (root / "protocol.json").write_text(json.dumps(record, indent=2))
    conversions = {m: [] for m in methods}
    for m in methods:
        (root / m).mkdir()
    for i in range(1 + args.warm_runs):
        for m in methods if i % 2 == 0 else reversed(methods):
            visit = f"warm-{i}" if i else "cold"
            row = run_worker(root, args.model, source, m, visit)
            if row["driver_sha256"] != record["files"]["llmcompressor.py"]:
                raise RuntimeError("Installed factor-gptq differs from this checkout")
            if i and any(
                row[key] != conversions[m][0][key]
                for key in ("tensors", "config_sha256")
            ):
                raise RuntimeError(f"{m} tensors or config changed between runs")
            conversions[m].append(row)
            print(
                f"  {row['phases']['quantize']['seconds']:.3f} s, "
                f"{row['factored']}/{row['packed']} factored, {len(row['fallbacks'])} RTN",
                flush=True,
            )
    scores = {m: run_worker(root, args.model, source, m, "score") for m in methods}
    summary = {}
    for m, rows in conversions.items():
        warm = [r["phases"]["quantize"]["seconds"] for r in rows[1:]]
        summary[m] = dict(
            cold_s=rows[0]["phases"]["quantize"]["seconds"],
            warm_median_s=statistics.median(warm) if warm else None,
            peak_mib=max(p["peak_bytes"] for r in rows for p in r["phases"].values())
            / 2**20,
            reserved_mib=max(
                p["reserved_bytes"] for r in rows for p in r["phases"].values()
            )
            / 2**20,
            host_peak_mib=max(r["host_peak_bytes"] for r in rows) / 2**20,
        )
        if len(methods) == 1:
            summary[m]["ppl"] = perplexities(scores[m]["sums"])
        elif m != methods[0]:
            summary[m]["quality"] = compare(
                scores[methods[0]]["sums"], scores[m]["sums"], baseline=methods[0]
            )
    report = dict(
        protocol=record, conversions=conversions, scores=scores, summary=summary
    )
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
