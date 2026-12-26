"""固定两套阅读程序，仅换材料摘要。"""

from pathlib import Path
import json
import hashlib
import argparse

ROOT = Path(__file__).resolve().parent
OTHER = ROOT.parent / "引文之间"
TARGETS = ["ethnicity", "the quadratic component of experience"]


def h(b):
    return hashlib.sha256(b).hexdigest()


def make():
    raw = (OTHER / "inputs.json").read_bytes()
    assert h(raw) == "ac227155f1e85b1fa448e8b1846cbd987ac667e96b749e0f97be0cf1bdee60c7"
    rows = json.loads(raw)
    for row in rows:
        row["prompts"] = [
            row["body"]
            + "\n"
            + f"Reference effect: {target}. Does the report attribute the weak evidence for the {which} effect entirely to the larger standard errors? Answer (yes or no):"
            for which in ["named", "other"]
            for target in TARGETS
        ]
    assert len({p for r in rows for p in r["prompts"]}) == 128
    contents = json.dumps(rows, ensure_ascii=False, indent=1).encode()
    yield "inputs.json", contents
    for file in ("probe.py", "probe_bloom.py"):
        script = (OTHER / file).read_bytes()
        assert script.count(h(raw).encode()) == 1
        yield file, script.replace(h(raw).encode(), h(contents).encode())


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    for file, content in make():
        if args.create:
            with (ROOT / file).open("xb") as f:
                f.write(content)
        assert (ROOT / file).read_bytes() == content
        print(file, h(content))
