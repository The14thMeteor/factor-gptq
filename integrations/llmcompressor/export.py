"""Build a native LLM Compressor patch from the same solver tested here."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "src" / "factor_gptq"
GPTQ = "llmcompressor/modifiers/gptq"


def new_file(source: Path, dest: str) -> str:
    lines = source.read_text(encoding="utf-8").splitlines()
    return (
        f"diff --git a/{dest} b/{dest}\n"
        "new file mode 100644\n"
        f"--- /dev/null\n+++ b/{dest}\n"
        f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{line}\n" for line in lines)
    )


def build_patch() -> bytes:
    patch = (HERE / "adapter.patch").read_text(encoding="utf-8")
    for module in ("factor.py", "refit.py"):
        patch += new_file(CORE / module, f"src/{GPTQ}/{module}")
    for test in sorted((HERE / "tests").glob("test_factor_*.py")):
        patch += new_file(test, f"tests/{GPTQ}/{test.name}")
    return patch.encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .patch file")
    args = parser.parse_args()
    data = build_patch()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(data)
    print(args.output)
