"""Recompute the reported statistics without models, PyTorch or a GPU."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

from inputs import DATA, MODELS, digest
from metrics import compare, perplexities

HISTORY = DATA / "historical.json.gz"
ORIGINAL_MODELS = ("qwen3", "qwen25", "smol", "pythia")
ARCHIVE_SHA = "e9fea1c0223ac8b9916afc7d42413ab0adfdf1088c4d199ae3b5f5c46fac4bde"


def quality(label, reference, candidate, baseline="dense"):
    result = compare(reference, candidate, baseline)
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


def load_report(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def replay(path):
    report = load_report(path)
    protocol = report["protocol"]
    name = protocol["model"]
    placement = "CPU offload" if protocol.get("low_vram") else "GPU resident"
    if protocol.get("methods") == ["native"]:
        placement = "CPU offload, native GPTQ"
    if protocol.get("standard_offload"):
        placement = "CPU offload, pinned staging and standard export"
    print(f"\n{name} | {placement} | warm calibration and quantization, peak memory")
    for method, rows in report["conversions"].items():
        scored = report["scores"][method]
        expected = scored["tensors"]
        if scored.get("offload_eval", False) != protocol.get("offload_eval", False):
            raise ValueError("Score placement differs from protocol")
        if len(rows) != 1 + protocol["warm_runs"]:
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
            summary["cold_s"] != rows[0]["phases"]["quantize"]["seconds"]
            or summary["warm_median_s"] != (median(seconds) if seconds else None)
            or summary["peak_mib"] != mib
        ):
            raise ValueError("Timing or memory summary differs from raw visits")
        memory = f"{mib:7.1f} MiB allocated"
        if "low_vram" in protocol:
            reserved = (
                max(p["reserved_bytes"] for r in rows for p in r["phases"].values())
                / 2**20
            )
            rss = max(r["host_peak_bytes"] for r in rows) / 2**20
            if reserved != summary["reserved_mib"] or rss != summary["host_peak_mib"]:
                raise ValueError("Reserved or host peak differs from raw runs")
            if any(
                r["low_vram"] != protocol["low_vram"]
                or r.get("standard_offload", False)
                != protocol.get("standard_offload", False)
                or r.get("one_module_at_a_time", False)
                != protocol.get("one_module_at_a_time", False)
                or r["driver_sha256"] != protocol["files"]["llmcompressor.py"]
                or r["config_sha256"] != rows[0]["config_sha256"]
                for r in rows
            ):
                raise ValueError("Placement, driver or model config changed")
            memory += f", {reserved:.1f} MiB reserved, {rss:.1f} MiB host RSS"
        time = f"{median(seconds):.3f} s" if seconds else "cold only"
        layers = f"{rows[0]['factored']}/{rows[0]['packed']} factored"
        print(f"{method:8} {time:>10}   {memory}   {layers}")
        if scored.get("offload_eval"):
            print_scoring(method, scored)
    if protocol.get("methods") in (["wide"], ["native"]):
        method = protocol["methods"][0]
        ppl = perplexities(report["scores"][method]["sums"])
        for panel, value in ppl.items():
            if not math.isclose(value, report["summary"][method]["ppl"][panel]):
                raise ValueError(f"Recomputed perplexity differs for {panel}")
            print(f"{panel:8} PPL {value:.5f}")
        return report
    baseline = protocol["methods"][0]
    print(f"PPL ratio vs {baseline} [one-sided 95% upper], official then reserved")
    for method, scored in report["scores"].items():
        if method != baseline:
            result = quality(
                method, report["scores"][baseline]["sums"], scored["sums"], baseline
            )
            ref = report["summary"][method]["quality"]
            if result["passed"] != ref["passed"]:
                raise ValueError("Recomputed quality decision differs from report")
            for group, scores in result["panels"].items():
                for k, value in scores.items():
                    if not math.isclose(value, ref["panels"][group][k], rel_tol=1e-10):
                        raise ValueError(f"Recomputed {method}/{group}/{k} differs")
    return report


def print_scoring(method, row):
    print(
        f"  {method:5} scoring with CPU offload | "
        f"{row['peak_bytes'] / 2**20:.1f} MiB allocated, "
        f"{row['reserved_bytes'] / 2**20:.1f} MiB reserved, {row['seconds']:.2f} s"
    )


def compare_scoring(model, reference, runs):
    for method, expected in reference.items():
        checks = runs[method]
        for mode in ("per_article", "per_layer"):
            row = checks[mode]
            if (
                not row["offload_eval"]
                or row["loss_sha256"] != checks["original_sha256"]
                or row["tensors"] != expected["tensors"]
                or row["sums"] != expected["sums"]
            ):
                raise ValueError(f"{model}/{method} {mode} scoring differs")
        print_scoring(method, checks["per_layer"])


def compare_placements(results):
    files = load_report(results / "checkpoint-files.json")["models"]
    scores = load_report(results / "scoring.json.gz")["scores"]
    for model in MODELS:
        resident = replay(results / f"{model}-resident.json.gz")
        offload = replay(results / f"{model}-offload.json.gz")
        reference = resident["protocol"]
        if reference["model"] != model:
            raise ValueError(f"Expected {model} report")
        if reference["low_vram"] or not offload["protocol"]["low_vram"]:
            raise ValueError("Unexpected placement")
        comparisons = [offload]
        if model in ORIGINAL_MODELS:
            path = results.parent / "2026-12-19" / f"{model}.json.gz"
            comparisons.append(load_report(path))
        for report in comparisons:
            for key in ("model", "inputs", "methods", "warm_runs"):
                if report["protocol"][key] != reference[key]:
                    raise ValueError(f"{model} changed protocol field {key}")
            for method in reference["methods"]:
                score = report["scores"][method]
                for key in ("tensors", "sums"):
                    if score[key] != resident["scores"][method][key]:
                        raise ValueError(f"{model}/{method} {key} differ")
        for method in reference["methods"]:
            left, right = (r["conversions"][method][0] for r in (resident, offload))
            checkpoint = files[model][method]
            if checkpoint["resident"] != checkpoint["offload"] or not (
                left["weight_bytes"] == checkpoint["bytes"] == right["weight_bytes"]
            ):
                raise ValueError(f"{model}/{method} checkpoint hash or size differs")
            for key in (
                "config_sha256",
                "code",
                "rank",
                "min_width",
                "seed",
                "observer",
            ):
                if left[key] != right[key]:
                    raise ValueError(
                        f"{model}/{method} {key} differs across placements"
                    )
        print(
            "Tensor hashes, model configs and per-article losses match across placements."
        )
        compare_scoring(model, resident["scores"], scores[model])


def controls(path, reference):
    checks = load_report(path)
    ref = load_report(reference)
    print(f"\n{checks['model']} compatibility checks | peak allocated (MiB)")
    for label, row in checks["conversions"].items():
        method = row["method"]
        original = ref["conversions"][method][0]
        if any(
            row.get(k) != original.get(k)
            for k in ("tensors", "config_sha256", "low_vram", "calls", "fallbacks")
        ):
            raise ValueError(f"{label} export differs from the {method} run")
        peak = max(p["peak_bytes"] for p in row["phases"].values()) / 2**20
        print(f"{label:14} {peak:7.1f} MiB    matches {method}")
    for label in checks.get("out_of_memory", {}):
        print(f"{label:14} out of memory")


def windows_memory(path):
    study = load_report(path)
    print("\nQwen2.5-7B | highest sampled Windows dedicated GPU memory")
    examples = load_report(path.with_name("example-allocator.json.gz"))["runs"]
    traces = study["traces"] | {f"example-{k}": v for k, v in examples.items()}
    for label, trace in traces.items():
        if trace.get("out_of_memory"):
            print(f"{label:24} out of memory")
            continue
        peak = max(size for _, size in trace["samples_ms_bytes"] if size is not None)
        if peak != trace["peak_bytes"]:
            raise ValueError(f"{label} peak differs from the Windows samples")
        print(f"{label:24} {peak / 2**20:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", nargs="*", type=Path, help="report.json or report.json.gz"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--low-vram", action="store_true", help="compare weight placement"
    )
    modes.add_argument(
        "--historical",
        action="store_true",
        help="replay the older five-GPU and four-model runs",
    )
    args = parser.parse_args()
    if args.report and (args.low_vram or args.historical):
        parser.error("pass report paths or select a bundled comparison")
    if args.historical:
        archive()
    elif args.low_vram:
        results = DATA.parents[1] / "results" / "2026-12-20"
        compare_placements(results)
        controls(results / "writeback.json", results / "qwen3-offload.json.gz")
        controls(
            results / "qwen25-7b-controls.json", results / "qwen25-7b-offload.json.gz"
        )
        windows_memory(results / "windows-memory.json.gz")
    else:
        results = DATA.parents[1] / "results" / "2026-12-19"
        for path in args.report or [results / f"{m}.json.gz" for m in ORIGINAL_MODELS]:
            replay(path)
        if not args.report:
            controls(results / "controls.json", results / "qwen3.json.gz")
