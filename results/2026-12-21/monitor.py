"""Run a single-GPU model benchmark with a chosen amount of free memory."""

import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import pynvml as nvml

MIB = 1 << 20


def hold(target_mib):
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Use a dedicated single-GPU host")
    torch.empty(1, device="cuda").fill_(1)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    n = math.ceil(free / MIB) - target_mib
    if n < 1:
        raise ValueError("The requested amount exceeds available CUDA memory")
    buffer = torch.empty(n * MIB, device="cuda", dtype=torch.uint8).fill_(37)
    torch.cuda.synchronize()
    return buffer, torch.cuda.mem_get_info()[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--free-mib", type=int, default=0, help="0 leaves the GPU untouched")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if not args.command or args.free_mib < 0:
        p.error("provide a Python script and a nonnegative budget")
    if any(os.getenv(k) for k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")):
        p.error("unset allocator overrides before measuring free memory")
    nvml.nvmlInit()
    if nvml.nvmlDeviceGetCount() != 1:
        raise RuntimeError("Expected a dedicated single GPU visible to NVML")
    gpu = nvml.nvmlDeviceGetHandleByIndex(0)

    def free():
        return nvml.nvmlDeviceGetMemoryInfo(gpu).free

    meta = dict(
        device=nvml.nvmlDeviceGetName(gpu),
        target_mib=args.free_mib,
        command=args.command,
        free_before_hold=free(),
        total_bytes=nvml.nvmlDeviceGetMemoryInfo(gpu).total,
    )
    if args.free_mib:
        buffer, meta["cuda_free"] = hold(args.free_mib)
        meta["buffer_bytes"] = buffer.numel()
    time.sleep(0.2)
    meta["free_at_launch"] = free()
    if args.free_mib and not all(
        (args.free_mib - 8) * MIB <= meta[k] <= args.free_mib * MIB
        for k in ("free_at_launch", "cuda_free")
    ):
        raise ValueError(f"Free memory outside target: {meta}")

    path = args.out
    print(json.dumps(meta), flush=True)
    root = Path(args.command[args.command.index("--out") + 1])
    logs = [
        root / method / (stage + ".log")
        for stage in ("cold", "score")
        for method in ("dense", "wide")
    ]
    if root.exists():
        p.error("use a new benchmark directory")
    with gzip.open(path.with_suffix(".csv.gz"), "xt") as f:
        rows = csv.writer(f)
        rows.writerow(("unix_ns", "free_bytes", "worker"))
        start = time.monotonic()
        with subprocess.Popen([sys.executable, *args.command]) as proc:
            while proc.poll() is None:
                label = next(
                    (
                        log.parent.name + "/" + log.stem
                        for log in reversed(logs)
                        if log.exists()
                    ),
                    "setup",
                )
                rows.writerow((time.time_ns(), free(), label))
                time.sleep(0.02)
            meta["returncode"] = proc.returncode
            meta["elapsed_s"] = time.monotonic() - start
    meta["free_after_exit"] = free()
    if args.free_mib:
        assert buffer[0].item() == buffer[-1].item() == 37
    with path.with_suffix(".json").open("x") as f:
        json.dump(meta, f, indent=2)
    return meta["returncode"]


if __name__ == "__main__":
    sys.exit(main())
