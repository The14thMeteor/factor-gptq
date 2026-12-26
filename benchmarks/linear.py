"""Measure the PyTorch reference on a single layer with synthetic inputs."""

import argparse
import hashlib
import inspect
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from factor_gptq import quantize
from factor_gptq.factor import effective_rank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--weight-dtype", choices=["float32", "bfloat16", "float16"], default="float32"
    )
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--refit-scales", action="store_true", help="also time scale refitting"
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    n, rank = args.width, args.rank
    if min(n, args.rows, rank, args.repeats) <= 0 or effective_rank(n, rank) is None:
        p.error("use positive sizes with width > 2 * rank + 1")
    if args.out and args.out.exists():
        p.error("use a new output file")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    cuda = args.device == "cuda"
    rng = torch.Generator().manual_seed(args.seed)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float32)

    # Generate on CPU so both devices see the same weights and activations.
    weight = normal(args.rows, n).to(
        args.device, dtype=getattr(torch, args.weight_dtype)
    )
    basis = normal(32, n) / 32**0.5

    def sample(count):
        return (normal(count, 32) @ basis + 0.25 * normal(count, n)).to(args.device)

    train, test = sample(512), sample(256)
    target = test @ weight.float().T

    def error(w):
        return ((test @ w.T - target).square().sum() / target.square().sum()).item()

    source = Path(inspect.getfile(effective_rank)).parent
    info = dict(
        torch=torch.__version__,
        python=platform.python_version(),
        platform=platform.system(),
        gpu=torch.cuda.get_device_name() if cuda else None,
        dtype="float32",
        weight_dtype=args.weight_dtype,
        threads=4,
        width=n,
        rows=args.rows,
        rank=rank,
        seed=args.seed,
        device=args.device,
        calibration=512,
        held_out=256,
        group_size=128,
        block_size=128,
        damping=0.01,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        code={
            f: hashlib.sha256((source / f).read_bytes()).hexdigest()
            for f in ("quantize.py", "factor.py", "refit.py")
        },
    )
    variants = {"dense": None, "factor": rank}
    if args.refit_scales:
        variants["refit"] = rank
    samples = {label: [] for label in variants}
    for i in range(args.repeats + 1):
        for label in variants if i % 2 == 0 else reversed(variants):
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            q = quantize(
                weight,
                train.split(64),
                rank=variants[label],
                seed=args.seed,
                refit_scales=label == "refit",
            )
            if cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() - base if cuda else None
            if not i and label == "dense":
                grid = q.scales.repeat_interleave(q.group_size, dim=1)[:, :n]
                info["rtn_relative_squared_error"] = error(
                    (weight / grid).round().clamp(-8, 7) * grid
                )
                del grid
            row = dict(
                seconds=elapsed,
                extra_cuda_peak_bytes=peak,
                used_rtn=q.used_rtn,
                relative_squared_error=error(q.dequantize()),
                sha256=hashlib.sha256(
                    q.packed.cpu().numpy().tobytes() + q.scales.cpu().numpy().tobytes()
                ).hexdigest(),
            )
            samples[label].append(row)
            del q
    report = {"setup": info, "runs": samples, "summary": {}}
    for label, runs in samples.items():
        warm = runs[1:]
        report["summary"][label] = dict(
            warm_median_s=statistics.median(r["seconds"] for r in warm),
            statistic_bytes=4 * n * (n if label == "dense" else 2 * rank + 1),
            relative_squared_error=warm[0]["relative_squared_error"],
            stable=len({r["sha256"] for r in runs}) == 1,
            any_rtn=any(r["used_rtn"] for r in runs),
        )
        if cuda:
            report["summary"][label]["extra_cuda_peak_bytes"] = max(
                r["extra_cuda_peak_bytes"] for r in runs
            )
    print(json.dumps(report["summary"], indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
