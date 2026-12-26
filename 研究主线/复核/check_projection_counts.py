"""只核对论文集版表 3 印刷列。反推已声明的计数假设，不读取模型。
python -B -X utf8 check_projection_counts.py proceedings.pdf [tokenizer.json]
"""

from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import sys
from unicodedata import normalize

import fitz
from check_table3 import COLUMNS, PDF_HASH

MILLION = 10**6
ERR = MILLION // 2


def parse(path):
    assert sha256(path.read_bytes()).hexdigest() == PDF_HASH
    with fitz.open(path) as doc:
        page = doc[8]
        lines = sorted(
            d["rect"].y0
            for d in page.get_drawings()
            if d["rect"].width > 350 and d["rect"].height < 1
        )
        assert len(lines) == 9
        pts = [((x + r) / 2, y, s) for x, y, r, _, s, *_ in page.get_text("words")]
        # 只取表格横线以内。未列的值保持空白。E 为文字说明，排除。
        raw = []
        for j in [1, 2, 3, 4, 5, 7]:
            group = sorted(
                (y, x, v) for x, y, v in pts if lines[j] < y < lines[j + 1] and x >= 140
            )
            starts = []
            for y, x, v in group:
                if not starts or abs(y - starts[-1]) > 1:
                    starts.append(y)
                    raw.append([])
                raw[-1].append((x, v))
        assert len(raw) == 19 and len(raw[0]) == len(COLUMNS)
        header = dict(zip(COLUMNS, sorted(x for x, _ in raw[0]), strict=True))
        printed = []
        for row in raw:
            cells = {}
            for x, w in row:
                name = min(header, key=lambda k: abs(x - header[k]))
                assert abs(x - header[name]) < 2 and name not in cells
                cells[name] = w
            printed.append(cells)
        assert set(printed[5]) == set(printed[6]) == {"dk", "PPL", "BLEU", "params"}
        assert (
            printed[-1]["params"] == "213"
            and "dk" not in printed[-1]
            and "dv" not in printed[-1]
        )
        return printed


def split(printed):
    # 输入和另存的参数栏分开。PPL 与 BLEU 均不参与估算。
    x = [{k: int(v) for k, v in s.items() if k in COLUMNS[:6]} for s in printed]
    cnt = {
        i: int(r["params"]) * MILLION for i, r in enumerate(printed) if "params" in r
    }
    return x, cnt


def size(s):
    return s["N"] * s["dmodel"] * (6 * s["h"] * (s["dk"] + s["dv"]) + 4 * s["dff"])


def residue(s, n):
    d = s["dmodel"]
    return (Q(n - size(s) - ERR, d), Q(n - size(s) + ERR, d))


def intersection(intervals):
    return (max(a for a, b in intervals), min(b for a, b in intervals))


def feasible(intervals):
    low, high = intersection(intervals)
    return low <= high


def variants(x, ids, h, v):
    return [(j, x[0] | x[j] | {"h": h, "dv": v}) for j in ids]


def verify(x, cnt):
    base = x[0]
    config = [base | r for r in x]
    assert (config[4]["h"], config[4]["dk"], config[4]["dv"]) == (32, 16, 16)
    assert config[0]["N"] == 6 and config[0]["dmodel"] == 512
    coeff = 6 * base["N"] * base["dmodel"]
    assert coeff == 18432 and (x[5]["dk"], x[6]["dk"]) == (16, 32)
    diff = cnt[6] - cnt[5]
    assert diff == 2 * MILLION
    lower, upper = Q(diff - 2 * ERR, coeff * 16), Q(diff + 2 * ERR, coeff * 16)
    assert list(range(lower.__ceil__(), upper.__floor__() + 1)) == list(range(4, 11))
    print(
        "两行的差，预期",
        [(h, coeff * 16 * h) for h in (8, 32)],
        "允许头数",
        lower,
        upper,
    )

    def intervals(ids, h, v):
        return [residue(s, cnt[j]) for j, s in variants(x, ids, h, v)]

    # 两条候选对同一张表共用其他项。先固定输入，参数值仅在比较时使用。
    hs = sorted({r["h"] for r in x[:5]})
    vs = sorted({r["dv"] for r in x[:5]})
    cal_ids = [0] + list(range(7, 14))
    cal = {i: residue(config[i], cnt[i]) for i in cal_ids}
    qlo, qhi = intersection(cal.values())
    assert qlo == cal[12][0] == Q("41099.0625") and qhi == cal[8][1] == Q("41288.8125")
    assert intersection([cal[8], cal[12]]) == (qlo, qhi)
    calibrated = [(qlo, qhi)]
    print("基线与 C 校准", qlo, qhi)
    print(
        "B 两行预测范围",
        [[size(config[i]) + v * 512 for v in (qlo, qhi)] for i in (5, 6)],
    )
    for j in [5, 6]:
        assert all(abs(size(config[j]) + v * 512 - cnt[j]) <= ERR for v in (qlo, qhi))
    for ids, expect in [
        ([5], [(8, 64)]),
        ([6], [(8, 64), (16, 16)]),
        ([5, 6], [(8, 64)]),
    ]:
        fits = [
            (h, v)
            for h, v in product(hs, vs)
            if feasible(calibrated + intervals(ids, h, v))
        ]
        assert fits == expect
        print("共用 h、dv，检查行", ids, "候选", fits)
    unrestricted = []
    # 头数由差给出，值维的上界用第一行与校准下界。
    for h in range(4, 11):
        limit = (cnt[5] + ERR - 512 * qlo - 4 * 6 * 512 * 2048) // (coeff * h) - 16
        for v in range(1, limit + 1):
            if feasible(calibrated + intervals([5, 6], h, v)):
                unrestricted.append((h, v))
    assert len(unrestricted) == 35
    assert [p for p in unrestricted if p[0] * p[1] == 512] == [(8, 64)]
    print(
        "任意正整数",
        len(unrestricted),
        "各头数的值维范围",
        [
            (h, min(vs), max(vs))
            for h in range(4, 11)
            if (vs := [v for z, v in unrestricted if z == h])
        ],
    )

    # 哪个输入的变化与另一个输入的变化相抵。只依赖 N 和 d_model 相同的两行。
    def projection(s):
        return s["h"] * (s["dk"] + s["dv"])

    pairs = [
        (i, j)
        for i, j in combinations(cnt, 2)
        if all(config[i][k] == config[j][k] for k in ("N", "dmodel"))
        and projection(config[i]) == projection(config[j])
        and config[i]["dff"] != config[j]["dff"]
    ]
    assert pairs == [(0, 12), (0, 13), (11, 18), (12, 13)]
    conflicts = []
    for i, j in pairs:
        calc = size(config[j]) - size(config[i])
        printed = cnt[j] - cnt[i]
        rem = printed - calc
        print("前馈层对照", i, j, "计算、印刷差及剩余", calc, printed, rem)
        if abs(rem) > 2 * ERR:
            conflicts.append((i, j, abs(rem) - 2 * ERR))
    assert conflicts == [(11, 18, 4331648)]
    assert not feasible([residue(config[11], cnt[11]), residue(config[18], cnt[18])])
    assert all(size(config[18]) + v * 1024 > cnt[18] + ERR for v in (qlo, qhi))
    print("big 预测范围", [size(config[18]) + v * 1024 for v in (qlo, qhi)])
    # 只看末端两行的权重矩阵尺寸，允许共同系数未知。
    lo1, hi1 = [
        Q(cnt[13] - cnt[12] + s * 2 * ERR, 6 * 512 * (4096 - 1024)) for s in [-1, 1]
    ]
    lo2, hi2 = [
        Q(cnt[18] - cnt[11] + s * 2 * ERR, 6 * 1024 * (4096 - 2048)) for s in [-1, 1]
    ]
    print("共同系数的两个区间", float(lo1), float(hi1), float(lo2), float(hi2))
    assert lo2 < hi2 < lo1 < 4 < hi1
    assert not feasible([intervals([6], 16, 16)[0], intervals([5], 16, 16)[0]])


def tokens(path, tkpath):
    from tokenizers import Tokenizer

    assert (
        sha256(tkpath.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tok = Tokenizer.from_file(str(tkpath))
    with fitz.open(path) as f:
        s = " ".join(normalize("NFKC", f[8].get_text()).split())
    enc = tok.encode(s, add_special_tokens=False)
    assert len(enc.ids) == 859
    for i, j, w in [
        (20, 21, "base"),
        (144, 146, "65"),
        (244, 246, "58"),
        (260, 262, "60"),
        (293, 295, "50"),
        (376, 378, "53"),
        (524, 529, "reducing the attention key size"),
        (534, 536, "This suggests"),
        (552, 555, "may be beneficial"),
    ]:
        assert s[enc.offsets[i][0] : enc.offsets[j - 1][1]].strip() == w
    print("第 9 页 Qwen 原生词位与读数相符")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    path = Path(sys.argv[1])
    verify(*split(parse(path)))
    if len(sys.argv) == 3:
        tokens(path, Path(sys.argv[2]))
    print("OK")
