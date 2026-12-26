"""在临时目录还原五次计算。不会启动模型、联网或改写原始提交。
默认只核标准库计算。--lp 还需 SciPy，最后一次线性规划应报告无界。
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from hashlib import sha256

BASE = Path(__file__).resolve().parent
SIX = BASE.parent / "六园移除"


def archived():
    files = json.loads((BASE / "核验清单.json").read_bytes())
    for name, digest in files.items():
        assert sha256((BASE / name).read_bytes()).hexdigest() == digest, name
    print("已核摘要", len(files))


def execute(
    folder, inputs, code="verify.py", args=(), expected="result.json", exit_code=0
):
    with TemporaryDirectory() as d:
        work = Path(d)
        for name in (code,) + inputs:
            (work / name).write_bytes((folder / name).read_bytes())
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", code, *args],
            cwd=work,
            timeout=30,
            capture_output=True,
        )
        if result.returncode != exit_code:
            raise RuntimeError(
                folder,
                result.returncode,
                result.stderr.decode("utf8", errors="replace")[-400:],
            )
        got = json.loads((work / "result.json").read_bytes())
        if exit_code:
            assert b"unbounded" in result.stderr and len(got["errors"]) == 1
        observed = json.loads((folder / expected).read_bytes())
        if not exit_code:
            assert got == observed
        else:
            from check_gain import audit
            from fractions import Fraction as F

            src = json.loads((folder / "data.json").read_bytes())
            xs = [tuple(map(F, t)) for t in src]
            reduced = [
                tuple((x - y) / 2 for x, y in zip(a, b, strict=True))
                for a, b in zip(xs[::2], xs[1::2], strict=True)
            ]
            assert got["errors"][0]["input"] == "paired" and got["errors"][0]["lp"] == 4
            for name, rows in (("raw", xs), ("paired", reduced)):
                audit(rows, got[name])
            print("本机是否返回完全相同的最优解与消息", got == observed)
        print(folder.name, "复现", result.returncode)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lp", action="store_true")
    options = ap.parse_args()
    archived()
    execute(SIX, ("data.json",))
    execute(SIX / "版本复算", ("data.json",))
    execute(BASE / "数值复算", ("numbers.json",))
    from check_extract import test

    assert test()[0] == (BASE / "文字提取" / "held.json").read_bytes()
    if options.lp:
        execute(BASE / "单调复算", ("data.json",), exit_code=1)
