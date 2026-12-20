"""Check the saved output-head results or compare two fresh model.py runs."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from inputs import SHAPES

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "2026-12-21-head"


def read_run(path):
    report = json.loads((path / "report.json").read_bytes())
    methods = report["protocol"]["methods"]
    if len(methods) != 1:
        raise ValueError("Use --native-gptq or --factor-only to run one method")
    method = methods[0]
    score = report["scores"][method]
    data = gzip.decompress((path / method / "token-nll.json.gz").read_bytes())
    raw = json.loads(data)
    for panel in ("official", "reserved"):
        count, size = SHAPES[panel]
        rows = raw[panel]
        if (
            len(rows) != count
            or any(len(row) != size - 1 for row in rows)
            or list(map(math.fsum, rows)) != score["sums"][panel]
        ):
            raise ValueError(f"Unexpected token losses for {panel} in {path}")
    return dict(
        runs=report["conversions"][method],
        inputs=report["protocol"]["inputs"],
        protocol=report["protocol"],
        score=score,
        loss_sha256=hashlib.sha256(data).hexdigest(),
    )


def compare(label, before, after):
    first = before["runs"][0]
    for result in (before, after):
        for key in ("inputs", "loss_sha256"):
            if result[key] != before[key]:
                raise ValueError(f"{label}: different {key}")
        for key in ("tensors", "offload_eval", "sums", "forwards", "subgraph_forwards"):
            if result["score"][key] != before["score"][key]:
                raise ValueError(f"{label}: different scoring {key}")
        for row in result["runs"]:
            if row["tensors"] != result["score"]["tensors"]:
                raise ValueError(f"{label}: reloaded a different checkpoint")
            for key in (
                "model",
                "revision",
                "method",
                "low_vram",
                "standard_offload",
                "one_module_at_a_time",
                "batch",
                "batches",
                "rank",
                "min_width",
                "observer",
                "gpu",
                "packages",
                "code",
                "driver_sha256",
                "seed",
                "packed",
                "factored",
                "fallbacks",
                "config_sha256",
                "weight_bytes",
                "calls",
                "real_head_logits",
            ):
                if row.get(key) != first.get(key):
                    raise ValueError(f"{label}: different {key}")

    print_peaks(label, before["runs"], after["runs"])


def print_peaks(label, before, after):
    def peaks(rows):
        phases = [p for r in rows for p in r["phases"].values()]
        return [
            max(p[k] for p in phases) / 2**20 for k in ("peak_bytes", "reserved_bytes")
        ]

    (a, r), (b, s) = peaks(before), peaks(after)
    print(
        f"{label:30} {a:7.1f} -> {b:7.1f} allocated, "
        f"{r:6.0f} -> {s:6.0f} reserved (MiB)"
    )


def load_archive(name):
    return json.loads(gzip.decompress((ARCHIVE / name).read_bytes()))


def check_exports(runs, labels, fields):
    reference = runs[labels[0]]
    for label in labels:
        row = runs[label]
        if row["status"] != "success":
            raise ValueError(f"{label}: expected a completed export")
        for key in fields:
            if row[key] != reference[key]:
                raise ValueError(f"{label}: different {key}")


def replay():
    archive = load_archive("pairs.json.gz")
    for patch in ("output-head.patch", "embedding-save.patch"):
        path = f"integrations/llmcompressor/{patch}"
        digest = hashlib.sha256((ARCHIVE.parents[1] / path).read_bytes()).hexdigest()
        if digest != archive["files"][path]:
            raise ValueError(f"Patch differs from the measured version: {path}")
    for label, case in archive["cases"].items():
        for variant, result in case.items():
            deferred = variant in ("head", "both", "limited")
            for row in result["runs"]:
                head = row["head"]
                reads = [size for size, _, active in head["reads"] if active]
                if reads != ([] if deferred else [head["bytes"]]):
                    raise ValueError(f"{label} {variant}: unexpected calibration reads")
            if variant != "parent":
                compare(f"{label} {variant}", case["parent"], result)

    standard = json.loads((ARCHIVE / "checks.json").read_bytes())["standard"]["cases"]
    cli = json.loads((ARCHIVE / "cli.json").read_bytes())

    def check_export(label, row, reference):
        for key in ("tensors", "config_sha256", "batches"):
            if row[key] != reference["runs"][0][key]:
                raise ValueError(f"{label}: different {key}")
        if row["loss_sha256"] != reference["loss_sha256"]:
            raise ValueError(f"{label}: different token losses")

    for model, pair in standard.items():
        reference = archive["cases"][f"factor-{model}"]["head"]
        for side in ("parent", "both"):
            check_export(f"standard {model} {side}", pair[side], reference)
        if pair["parent"]["calls"] != pair["both"]["calls"]:
            raise ValueError(f"standard {model}: different forward counts")
        print_peaks(f"standard-{model} both", [pair["parent"]], [pair["both"]])

    for method, case in (("standard", "factor-qwen25-7b"), ("native", "one-qwen25-7b")):
        row = cli[method]
        check_export(method, row, archive["cases"][case]["head"])
        phases = [*row["phases"].values(), row["score"]]
        if any(p["reserved_bytes"] > row["limit_mib"] * 2**20 for p in phases):
            raise ValueError(f"{method}: exceeded the allocator limit")

    fields = ("tensors", "config_sha256", "packed", "loss_sha256")
    text = load_archive("text.json.gz")["runs"]
    for labels in (("legacy4", "base4", "both4", "all3"), ("one3legacy", "one3")):
        check_exports(text, labels, (*fields, "batches", "different_files_from_legacy"))

    datafree = load_archive("datafree.json.gz")["runs"]
    for model, limit in (("qwen25-7b", 2048), ("qwen25", 512)):
        before, after = f"{model}-baseline-0", f"{model}-export-0"
        check_exports(datafree, (before, after, f"{model}-export-{limit}"), fields)
        print_peaks(f"data-free {model} save", [datafree[before]], [datafree[after]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="*", type=Path, help="two single-method run directories"
    )
    args = parser.parse_args()
    if not args.runs:
        replay()
    elif len(args.runs) == 2:
        before, after = map(read_run, args.runs)
        left, right = before["protocol"], after["protocol"]
        fields = ("offload_sha256", "helpers_sha256", "export_sha256")
        if all(before["runs"][0][key] == after["runs"][0][key] for key in fields):
            if left == right:
                parser.error("both runs used the same patches and allocator settings")
            for key in ("allocator_limit_mib", "allocator_config"):
                left.pop(key, None)
                right.pop(key, None)
        if left != right:
            parser.error("change only the patches or only the allocator settings")
        compare("local", before, after)
    else:
        parser.error("provide two run directories or no arguments")
