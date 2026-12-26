"""开发诊断。整篇搜索文字等式与代码赋值中的同名线性项，不执行任何文章代码。"""

from pathlib import Path
import argparse
from fractions import Fraction as R
from collections import defaultdict
import re
import json
import sys
import tarfile
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare_pair_article import read_blocks
from prepare import PKGS

NUM = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
NAME = r"[A-Za-z][A-Za-z0-9_]*"
FIRST = re.compile(
    rf"(?<![A-Za-z0-9_\\])(?P<lhs>{NAME})\s*&?\s*(?P<op><-|=(?!=))\s*(?P<const>[-+]?{NUM})"
)
TERM = re.compile(
    rf"\s*(?P<sign>[-+])\s*(?P<coef>{NUM})(?:\s*\*\s*|\s+)(?P<var>{NAME})(?![A-Za-z0-9_])"
)


def parse(rows):
    for i, (kind, s) in enumerate(rows):
        if not s or kind not in ("record", "p"):
            continue
        for m in FIRST.finditer(s):
            pos = m.end()
            rhs = [("1", R(m["const"]), m.span("const"))]
            while True:
                t = TERM.match(s, pos)
                if not t:
                    break
                rhs.append((t["var"], R(t["sign"] + t["coef"]), t.span("coef")))
                pos = t.end()
            if len(rhs) < 3 or len(set(k for k, _, _ in rhs)) != len(rhs):
                continue
            # 只认数值系数的仿射部分。允许末尾另接未解释的误差符号。
            tail = s[pos:].split("\n", 1)[0].strip()
            if tail and not re.match(r"^[+-]\s*\\[A-Za-z]", tail):
                continue
            yield {
                "row": i,
                "kind": kind,
                "lhs": m["lhs"],
                "at": [m.start(), pos],
                "rhs": {name: [str(num), list(span)] for name, num, span in rhs},
                "fragment": s[m.start() : pos],
            }


def compare(rows):
    expr = list(parse(rows))
    seen = defaultdict(list)
    out = []
    for j, r in enumerate(expr):
        fields = tuple(sorted(r["rhs"]))
        for k in seen[fields]:
            a, b = expr[k], r
            if a["kind"] == b["kind"]:
                continue
            # 容许任一端的名字多一个前缀，例如期望算子。
            if not (a["lhs"].endswith(b["lhs"]) or b["lhs"].endswith(a["lhs"])):
                continue
            diff = [key for key in fields if a["rhs"][key][0] != b["rhs"][key][0]]
            out.append([k, j, diff])
        seen[fields].append(j)
    return {"blocks": len(rows), "expressions": expr, "pairs": out}


def scan(packages):
    for stem, (digest, members) in PKGS.items():
        src = packages / (stem + ".tar.gz")
        assert sha256(src.read_bytes()).hexdigest() == digest
        with tarfile.open(src) as t:
            for member, h in members.items():
                raw = t.extractfile(
                    stem.split("_")[0] + "/inst/doc/" + member + ".html"
                ).read()
                assert sha256(raw).hexdigest() == h
                yield member, compare(read_blocks(raw))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("packages", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", type=Path)
    a = cli.parse_args()
    assert __debug__
    obj = dict(scan(a.packages))
    for k, r in obj.items():
        print(k, r["blocks"], len(r["expressions"]), r["pairs"])
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
    if a.check:
        assert obj == json.loads(a.check.read_bytes())
