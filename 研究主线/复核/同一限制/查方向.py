"""对已登记的文件名清单查找方向、理由和路线的措辞。不是自动语义判断。"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent.parent
BROAD = re.compile(r"(?:另[立开成算]|多[出算计]|独立的?|不同的?|各一|开辟|[两三四五六七八九十23456]个?|几)(?:[个条种项大])?(?:不同的?|独立的?|[新增])?(?:研究|解释|论证|探索)?(?:方向|机制|思路|理由|根据|论据|路径|视角|路线|原因|办法|发现|贡献|用途|工作)|(?:[两三四五六七八九十23456]条|多个)(?:独立)?(?:分支|线索|原理|推导|证据|判断|结论|通路|链条)|(?:[另分]开|多个|不同的|变换).{0,6}方向|新方向")
NARROW = re.compile(r"(?:另[立开成算]|多[出算计]|独立的?|不同的?|各一|开辟|[两三四五六七八九十23456]个?|几)(?:[个条种项大])?(?:不同的?|独立的?|[新增])?(?:研究|解释|论证|探索)?(?:方向|机制|思路|理由|根据|论据|视角|发现|贡献)|(?:[两三四五六七八九十23456]条|多个)(?:独立)?(?:分支|推导|证据|判断|结论)|新方向")
OUT = HERE / "查方向.json"


def key(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def main():
    scope = (HERE / "范围.json").read_text(encoding="utf8")
    files = json.loads(scope)["names"]
    assert len(set(files)) == len(files) == 269
    current = []
    for name in files:
        for n, line in enumerate((MAIN / name).read_text(encoding="utf-8-sig").splitlines(), 1):
            if "两种办法都被否决理由相同吗.md" in line:
                continue  # 本轮阅读后新增的四条回指
            b, q = BROAD.search(line), NARROW.search(line)
            assert not q or b
            if not b:
                continue
            m = q or b
            current.append(dict(file=name, line=n, sha256=key(line), narrow=bool(q),
                                excerpt=line[max(0,m.start()-24):m.end()+33]))
    if "--check" in sys.argv:
        saved = json.loads(OUT.read_bytes())
        assert key(scope) == saved["scope"]
        def fingerprints(rows):
            return Counter((r["file"],r["sha256"],r["narrow"],r["excerpt"]) for r in rows)
        assert not (fingerprints(saved["rows"]) - fingerprints(current))
        print("后来增列的命中行", sum((fingerprints(current) - fingerprints(saved["rows"])).values()))
        rows = saved["rows"]
    else:
        rows = current
    compact = [r for r in rows if r["narrow"]]
    stats = {t:dict(documents=len({r["file"]for r in seq}), rows=len(seq))
             for t,seq in [("broad",rows),("narrow",compact)]}
    assert [len(rows),len(compact)] == [376,193]
    if "--check" in sys.argv:
        assert stats == saved["summary"]
    else:
        with OUT.open("x",encoding="utf8")as f:
            json.dump(dict(scope=key(scope),summary=stats,rows=rows), f,ensure_ascii=False,indent=1)
            f.write("\n")
    print(stats)


if __name__ == "__main__":
    assert __debug__
    main()
