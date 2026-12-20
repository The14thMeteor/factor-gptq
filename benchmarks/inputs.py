"""Restore frozen WikiText windows and verify the source model before conversion."""

import gzip
import hashlib
import json
import struct
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
MODELS = json.loads((DATA / "models.json").read_text())
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
FILES = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
SHAPES = {"calibration": (32, 256), "official": (24, 1024), "reserved": (96, 512)}


def digest(path, git_blob=False):
    h = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def windows(name):
    key = MODELS[name].get("windows", name)
    return json.loads(gzip.decompress((DATA / "windows.json.gz").read_bytes()))[key]


def prepare(name, model_dir, corpus_dir, download=False):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    spec = MODELS[name]
    if download:
        from huggingface_hub import hf_hub_download, snapshot_download

        snapshot_download(
            spec["repo"],
            revision=spec["rev"],
            allow_patterns=list(spec["files"]),
            local_dir=model_dir,
        )
        for split in FILES:
            hf_hub_download(
                "Salesforce/wikitext",
                f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
                repo_type="dataset",
                revision=REVISION,
                local_dir=corpus_dir,
            )

    for file, expected in spec["files"].items():
        if digest(model_dir / file, len(expected) == 40) != expected:
            raise ValueError(f"Unexpected file for {name}: {file}")
    rows = {}
    for split, expected in FILES.items():
        path = corpus_dir / "wikitext-2-raw-v1" / f"{split}-00000-of-00001.parquet"
        if digest(path) != expected:
            raise ValueError(f"Wrong WikiText revision for {split}")
        rows[split] = pq.read_table(path, columns=["text"])["text"].to_pylist()

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    panels = windows(name)
    seen = set()
    inputs = {}
    for group, (count, length) in SHAPES.items():
        if len(panels[group]) != count:
            raise ValueError(f"Wrong number of windows for {group}")
        inputs[group] = []
        for split, i, j, offset, expected in panels[group]:
            if (split, i) in seen:
                raise ValueError(f"Repeated article {split}/{i}")
            seen.add((split, i))
            article = "\n".join(rows[split][i:j])
            ids = tokenizer(article, add_special_tokens=False, verbose=False)[
                "input_ids"
            ]
            ids = ids[offset : offset + length]
            raw = struct.pack(f"<{len(ids)}I", *ids)
            if len(ids) != length or hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Token mismatch in {group} at {split}/{i}")
            inputs[group].append(ids)
    return inputs
