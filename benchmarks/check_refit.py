"""Independent, untimed audit of a completed refit run. Keep per-layer hashes only."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from llmcompressor.modifiers.gptq import base
from safetensors import safe_open

from worker import SEED, convert
from inputs import MODELS


def fingerprint(tensor):
    return hashlib.sha256(
        tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    ).hexdigest()


def audit(model, src, root, out):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(
        3072 * 2**20 / torch.cuda.get_device_properties(0).total_memory, 0
    )
    train = json.loads((root / "inputs.json").read_bytes())["calibration"]
    control = json.loads((root / "refit/cold.json").read_bytes())
    refit = base.refit_scales_
    results = []

    @torch.no_grad()
    @torch.autocast(device_type="cuda", enabled=False)
    def trace(w, q, s, d, u, size, damping):
        assert q.dtype == torch.float32 and w.dtype == s.dtype == torch.bfloat16

        def codes():
            return (
                (q.view(*s.shape, size) / s.unsqueeze(-1))
                .round()
                .to(torch.int8)
                .view_as(q)
            )

        c = codes()
        assert c.amin() >= -8 and c.amax() <= 7
        orig = s.clone()
        ud = u.double()
        diagonal = d.double() + damping * (d.double() + ud.square().sum(-1)).mean()
        unequal = [0, 0]

        def loss():
            # Evaluate from scratch, including BF16 weight rounding in the second column.
            tiles = []
            for weight, values, code, scale in zip(
                w.split(128), q.split(128), c.split(128), s.split(128), strict=True
            ):
                linear = (
                    code.view(*scale.shape, size).float() * scale.float().unsqueeze(-1)
                ).view_as(values)
                unequal[0] += int((linear != values).sum())
                unequal[1] += int((linear.bfloat16() != values.bfloat16()).sum())

                def value(x):
                    e = weight.double() - x.double()
                    return (e.square() * diagonal).sum(1) + (e @ ud).square().sum(1)

                tiles.append(torch.stack([value(linear), value(values.to(w.dtype))], 1))
            return torch.cat(tiles).double()

        before = loss()
        max_before = unequal.copy()
        unequal = [0, 0]
        refit(w, q, s, d, u, size, damping)
        after = loss()
        assert torch.equal(c, codes())
        assert torch.all((s > 0) & s.isfinite())
        results.append(
            dict(
                codes_sha256=fingerprint(c),
                scales_sha256=fingerprint(s),
                offgrid_before=max_before,
                offgrid_after=unequal,
                max_increase_frac=((after - before) / before.clamp_min(1e-32))
                .amax(0)
                .tolist(),
                changed_rows=int((s != orig).any(-1).sum()),
                changed=int((s != orig).sum()),
                scales=s.numel(),
                rows=len(w),
                before=before.sum(0).tolist(),
                after=after.sum(0).tolist(),
                increased_rows=(after > before).sum(0).tolist(),
                increased_masked=((after > before) & (s == orig).all(-1)[:, None])
                .sum(0)
                .tolist(),
                decreased_rows=(after < before).sum(0).tolist(),
            )
        )

    with (
        TemporaryDirectory(dir=out.parent) as tmp,
        patch.object(base, "refit_scales_", trace),
    ):
        measured = convert(model, src, "refit", train, Path(tmp), low_vram=True)
    assert len(results) == measured["factored"] == control["factored"]
    for field in (
        "batches",
        "tensors",
        "calls",
        "config_sha256",
        "weight_bytes",
        "fallbacks",
        "code",
    ):
        assert measured[field] == control[field], field
    # Check the INT4 codes and actual scales in the previously timed native checkpoint.
    stored = {}
    with safe_open(
        root / "refit/export/model.safetensors", framework="pt", backend="pread"
    ) as f:
        for key in f.keys():
            if key.endswith("." + MODELS[model]["wide"] + ".weight_packed"):
                name = key.removesuffix(".weight_packed")
                shape = torch.Size(f.get_tensor(name + ".weight_shape").tolist())
                packed = unpack_from_int32(f.get_tensor(key), 4, shape)
                stored[name] = (
                    fingerprint(packed.to(torch.int8)),
                    fingerprint(f.get_tensor(name + ".weight_scale")),
                )
    assert Counter(stored.values()) == Counter(
        (r["codes_sha256"], r["scales_sha256"]) for r in results
    )
    report = dict(
        model=model,
        tensors=measured["tensors"],
        calls=measured["calls"],
        phases=measured["phases"],
        metrics=["fp32", "bf16"],
        rows=results,
    )
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        "OK",
        model,
        len(results),
        sum(r["changed"] for r in results),
        sum(r["scales"] for r in results),
    )
    for key in ("fp32", "bf16"):
        j = report["metrics"].index(key)
        print(
            key,
            sum(r["increased_rows"][j] for r in results),
            sum(r["after"][j] for r in results) / sum(r["before"][j] for r in results),
        )


if __name__ == "__main__":
    audit(sys.argv[1], *map(Path, sys.argv[2:]))
