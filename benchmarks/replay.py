"""Recompute the reported statistics without models, PyTorch or a GPU."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

from inputs import DATA, MODELS, digest
from metrics import compare

HISTORY = DATA / "historical.json.gz"
ARCHIVE_SHA = "e9fea1c0223ac8b9916afc7d42413ab0adfdf1088c4d199ae3b5f5c46fac4bde"


def quality(label, reference, candidate):
    result = compare(reference, candidate)
    text = []
    for item in result["panels"].values():
        text.append(f"{item['ratio']:.5f} [{item['upper95']:.5f}]")
    print(f"{label:23} {text[0]}  {text[1]}  {'pass' if result['passed'] else 'FAIL'}")
    return result


def archive():
    if digest(HISTORY) != ARCHIVE_SHA:
        raise ValueError("Unexpected archive checksum")
    history = json.loads(gzip.decompress(HISTORY.read_bytes()))
    print("Historical Qwen3-4B, warm load through save (s) and peak allocated (MiB)")
    print("Device           upstream  writeback  wide     upstream / writeback / wide")
    for name, row in history["devices"].items():
        conversions = row["conversions"]
        hashes = {conversions[m]["tensors"] for m in ("upstream", "writeback", "dense")}
        if len(hashes) != 1 or row["revision"] != MODELS["qwen3"]["rev"]:
            raise ValueError(f"Invalid dense controls for {name}")
        seconds, peaks = [], []
        for method in ("upstream", "writeback", "down"):
            warm = conversions[method]["visits"][1:]
            if len(warm) != 3:
                raise ValueError("Expected three warm conversions")
            seconds.append(median(sum(r["seconds"]) for r in warm))
            peaks.append(median(r["peak_bytes"] for r in warm) / 2**20)
        print(
            f"{name:16} "
            + "   ".join(f"{n:6.2f}" for n in seconds)
            + "     "
            + " / ".join(f"{n:6.1f}" for n in peaks)
        )
    print("\nHistorical PPL ratio [one-sided 95% upper], official then reserved")
    for group in ("models", "devices"):
        for label, row in history[group].items():
            sums = row["sums"]
            for method, title in (("down", "wide"), ("all", "all")):
                if method in sums:
                    quality(f"{label} {title}", sums["upstream"], sums[method])


def replay(path):
    data = path.read_bytes()
    report = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
    name = report["protocol"]["model"]
    print(f"\n{name} | warm quantization only (s), peak allocated (MiB)")
    for method, rows in report["conversions"].items():
        expected = report["scores"][method]["tensors"]
        if len(rows) != 1 + report["protocol"]["warm_runs"]:
            raise ValueError("Missing visits")
        if any(
            r["tensors"] != expected
            or r["revision"] != MODELS[name]["rev"]
            or r["method"] != method
            or r["model"] != name
            for r in rows
        ):
            raise ValueError(f"Inconsistent {method} conversion or reload")
        seconds = [r["phases"]["quantize"]["seconds"] for r in rows[1:]]
        mib = max(p["peak_bytes"] for r in rows for p in r["phases"].values()) / 2**20
        summary = report["summary"][method]
        if (
            summary["warm_median_s"] != (median(seconds) if seconds else None)
            or summary["peak_mib"] != mib
        ):
            raise ValueError("Timing or memory summary differs from raw visits")
        time = f"{median(seconds):.3f} s" if seconds else "cold only"
        print(
            f"{method:8} {time:>10}   {mib:7.1f} MiB    {rows[0]['factored']}/{rows[0]['packed']} factored"
        )
    print("PPL ratio [one-sided 95% upper], official then reserved")
    for method, scored in report["scores"].items():
        if method != "dense":
            result = quality(method, report["scores"]["dense"]["sums"], scored["sums"])
            ref = report["summary"][method]["quality"]
            if result["passed"] != ref["passed"]:
                raise ValueError("Recomputed quality decision differs from report")
            for group, scores in result["panels"].items():
                for k, value in scores.items():
                    if not math.isclose(value, ref["panels"][group][k], rel_tol=1e-10):
                        raise ValueError(f"Recomputed {method}/{group}/{k} differs")


def controls(results):
    ref = json.loads(gzip.decompress((results / "qwen3.json.gz").read_bytes()))
    checks = json.loads((results / "controls.json").read_bytes())
    print("\nQwen3-4B compatibility checks | peak allocated (MiB)")
    for label, row in checks["conversions"].items():
        method = row["method"]
        if row["tensors"] != ref["scores"][method]["tensors"]:
            raise ValueError(f"{label} export differs from the {method} run")
        peak = max(p["peak_bytes"] for p in row["phases"].values()) / 2**20
        print(f"{label:14} {peak:7.1f} MiB    matches {method}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", nargs="*", type=Path, help="report.json or report.json.gz"
    )
    parser.add_argument(
        "--historical",
        action="store_true",
        help="replay the older five-GPU and four-model runs",
    )
    args = parser.parse_args()
    if args.historical:
        archive()
    else:
        results = DATA.parents[1] / "results" / "2026-12-19"
        for path in args.report or [results / f"{m}.json.gz" for m in MODELS]:
            replay(path)
        if not args.report:
            controls(results)
