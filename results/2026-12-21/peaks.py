"""Recompute the sampled GPU peaks and compare stored output hashes offline."""

import gzip
import json
import math
from pathlib import Path


def check_text_exports(runs, scores):
    text = {
        k: v["checkpoints"]["example"]
        for k, v in runs.items()
        if "example" in v["checkpoints"]
    }
    for reference, other in (
        ("text-stock-3072", "text-repeat-3072"),
        ("text-stock-3072", "text-replay-4096"),
        ("text-single-3072", "text-single-4096"),
    ):
        if text[reference] != text[other]:
            raise ValueError(f"Batch or file mismatch in {other}")

    print("\nText export           Official   Reserved")
    for name, data in scores.items():
        if data["reference"]["files"] != text[name]["exports"]:
            raise ValueError(f"Scored the wrong export for {name}")
        sums = data["score"]["sums"]
        official = math.exp(math.fsum(sums["official"]) / (24 * 1023))
        reserved = math.exp(math.fsum(sums["reserved"]) / (96 * 511))
        print(f"{name:20} {official:9.5f}  {reserved:9.5f}")


def main():
    root = Path(__file__).parent
    with gzip.open(root / "memory.json.gz") as f:
        archive = json.load(f)
    runs = archive["runs"]
    full = runs["paired-full"]["checkpoints"]["wide"]
    print("Run                  Worker          Free MiB   Peak MiB   Left MiB")
    for name, run in runs.items():
        start = run["device"]["free_at_launch"]
        for worker, samples in run["samples_us_free_bytes"].items():
            if worker == "setup" and len(run["stats"]) > 1:
                continue
            low = min(free for _, free in samples)
            if low != run["stats"][worker]["min_free"]:
                raise ValueError(f"Inconsistent trace for {name} {worker}")
            label = "export" if worker == "setup" else worker
            values = (start, start - low, low)
            print(f"{name:20} {label:13}", *(f"{v / 2**20:10.1f}" for v in values))
        if run["device"]["returncode"]:
            print(f"  {run['error']}")
        wide = run["checkpoints"].get("wide")
        if wide and any(wide[k] != full[k] for k in ("exports", "nll_sha256")):
            raise ValueError(f"Checkpoint or token losses differ for {name}")
    check_text_exports(runs, archive["variable_input"]["scores"])


if __name__ == "__main__":
    main()
