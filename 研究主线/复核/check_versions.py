"""对照 Attention Is All You Need 的 arXiv v1、v2 与 NIPS 2017 论文集版。
python -B check_versions.py v1.pdf v2.pdf proceedings.pdf
使用同目录 check_table3.py、PyMuPDF。只读这三个指定版本。
第 9 页基线至 (D) 按原表对齐。未读取训练日志，不判断真实训练配置。
"""
from fractions import Fraction as F
from pathlib import Path
from sys import argv
from unicodedata import normalize

import fitz
from check_table3 import COLUMNS, INPUTS, PDF_HASH, extract, recover

HASHES = (
    "0a9bff1be3575cf9fe26a4a3d3a9175bc791ecec90de8b9deba4cff75d2b9476",
    "803b95695f178d1804b8cf66ab7ae3d7c8b94e044a045cbff8d9b37435ca4dd4",
    PDF_HASH,
)


def data(path, k):
    records = extract(path, expected_hash=HASHES[k], first_version=(k == 0))
    centers, rows = recover(records)
    with fitz.open(path) as doc:
        pages = [" ".join(normalize("NFKC", p.get_text()).split()) for p in doc]
    assert "inner-layer has" in pages[4] and "2048" in pages[4].split("inner-layer has", 1)[1][:35]
    assert "0.9 BLEU worse than the best setting" in " ".join(pages[7:9])
    named = []
    for group, y, cells in records:
        fields = {min(centers, key=lambda k: abs(centers[k] - x)): s for x, s in cells}
        assert len(fields) == len(cells)
        named.append(fields)
    assert set(named[0]) == set(COLUMNS)
    return rows, named


def limits(examples, target, rate):
    # 参数数四舍五入到百万，正数半入。检查所有可能的整数余项。
    half, million = 500_000, 1_000_000
    low = max(count * million - half - dim * rate for dim, count in examples)
    high = min(count * million + half - dim * rate for dim, count in examples)
    if high <= low:
        return (low, high), None
    # 剩余参数量 R 满足 low <= R < high，另有 L <= R + rate * q < H。
    left = (target * million - half - high) // rate + 1
    right = (target * million + half - 1 - low) // rate
    for width in (left - 1, left, right, right + 1, 1024, 2048):
        ok = max(low, target * million - half - width * rate) < min(high, target * million + half - width * rate)
        assert ok == (left <= width <= right)
    return (low, high), (left, right)


def check(paths):
    (r1, a), (r2, b), (r3, c) = [data(p, k) for k, p in enumerate(paths)]
    assert r2 == r3 and b == c and len(a) == len(b) == 18
    # 只按原组别及组内行序对齐。核实所有变体显式给出的九项输入及两个结果。
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        assert r1[i][0] == r2[i][0]
        assert (x["PPL"], x["BLEU"]) == (y["PPL"], y["BLEU"])
        changed = [k for k in INPUTS if x.get(k) != y.get(k)]
        assert changed == (["dff"] if i == 0 else [])
    assert (a[0]["dff"], b[0]["dff"]) == ("1024", "2048")
    constant = [i for i in range(1, 18) if "dff" in a[i]]
    varied = [i for i in range(1, 18) if r1[i][2] != r2[i][2]]
    assert constant == [12, 13] and varied == [i for i in range(1, 18) if i not in constant]
    def contrasts(records):
        base = int(records[0][2]["dff"])
        return [int(r[2]["dff"]) - base for r in records]
    old, new = contrasts(r1), contrasts(r2)
    assert [i for i in range(1, 18) if old[i] != new[i]] == constant
    assert [(old[i], new[i]) for i in constant] == [(0, -1024), (3072, 2048)]
    assert [i for i in range(1, 18) if r1[i][3] != r2[i][3]] == [12]
    assert r1[12][2] == r1[0][2] and r2[12][3] == ("dff",)
    for rows, unique in [(r1, 17), (r2, 18)]:
        assert len({tuple(r[2].values()) for r in rows}) == unique
    print("旧版与新版同一行的设置不同", varied)
    print("显式列出前馈宽度的变体", constant, "两版均保留原数")
    print("这两行的相对增减", [(old[i], new[i]) for i in constant])
    print("相对基线的改动列集合发生改变", [12])
    print("首版变体 12 与基线所列输入一致，参数数却为", a[12]["params"], a[0]["params"], "百万")
    anchors = [(int(a[i]["dff"]), int(a[i]["params"])) for i in constant]
    n, dmodel = int(a[0]["N"]), int(a[0]["dmodel"])
    for bias, expected in ((1, (1983,2080)), (0, (1981,2081))):
        rate = 2*n*(2*dmodel+bias)
        offset, q = limits(anchors, int(a[0]["params"]), rate)
        assert q == expected
        print("每一维的参数增量", rate, "余项左闭右开区间", offset, "宽度闭区间", q)
    sweep = (0, 1, 2, 3, 4)
    bleu = {i: F(a[i]["BLEU"]) for i in sweep}
    best = max(bleu.values())
    assert best - bleu[1] == F(9,10)
    assert {i for i,v in bleu.items() if v == best} == {0, 3}
    print("按印刷值，基线和 A 组合计并列最高的头数", [r1[i][2]["h"] for i in sweep if bleu[i] == best])
    assert F(b[16]["PPL"]) < F(b[0]["PPL"]) and F(b[16]["BLEU"]) < F(b[0]["BLEU"])
    assert r2[16][3] == ("eps",) and b[16]["eps"] == "0.0"
    print("关掉标签平滑到恢复基线", [(b[i]["PPL"], b[i]["BLEU"]) for i in (16,0)])


if __name__ == "__main__":
    if len(argv) != 4:
        raise SystemExit("用法  python -B check_versions.py v1.pdf v2.pdf 论文集版.pdf")
    check([Path(s) for s in argv[1:]])
