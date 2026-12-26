"""复查《万章上》冻结提议和两卷《史记》。不运行模型。
python -B -X utf8 check_shiji_roles.py 原件目录 [tokenizer.json]
可按各定版的 oldid.html 存放，见正文与下列摘要。
"""

from collections import defaultdict, Counter
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import sys
from bs4 import BeautifulSoup
from check_wanzhang import clean, first, read_notes, original
from propose_wanzhang_roles import propose

HERE = Path(__file__).resolve().parent
LOCKS = {
    "propose_wanzhang_roles.py": "85cf73d045418104c5485db86c39027bf37501e3053d3365096b3ff72eeb8ea5",
    "万章上角色-查史记前.md": "f3975bdade26fe0623728e5c548e74ca7df3149238d075b0f8bb1082a4b0edca",
}
BOOKS = {
    "001": (
        13508749,
        "2aa585586e966548e5eb6251f382ab53988f881baf08e561bbca76d5c6e5f92c",
        "919ddd1b3767747bc87e06e70d4dea1be1c6a3de1d43a21b1970485c0ac41faf",
    ),
    "002": (
        13508752,
        "8fb766f4200f1f857f0558baef4ddc610b1d4a9ec5d5423f4ecaa8816faa3443",
        "a1d2baddeddd6cba8df6d3aef6e881c76303ca213204737ab3573dc4f7fd8d49",
    ),
}


def read_book(folder, no):
    rev, body_hash, mark_hash = BOOKS[no]
    p = folder / f"{rev}.html"
    if not p.exists():
        p = folder / f"openo1_shiji{no}_20261221.html"
    s = BeautifulSoup(p.read_text(encoding="utf8"), "html.parser")
    e = max(
        s.select("#mw-content-text .mw-parser-output"), key=lambda x: len(x.select("p"))
    )
    for z in e.select("table,sup,.reference,.mw-editsection,.licenseContainer"):
        z.decompose()
    ps = []
    rows = []
    for q in e.select("p"):
        if not q.get_text().strip():
            continue
        ps.append(q.get_text().strip())
        assert "●" not in ps[-1]
        spans = []
        for r in q.select('span[style*="underline"]'):
            if r.find_parent("span", style=lambda z: z and "underline" in z):
                continue
            spans.append(r.get_text())
            r.replace_with("●")
        rows.append((q.get_text().strip(), spans))
        assert rows[-1][0].count("●") == len(spans)
    assert sha256("\n".join(ps).encode()).hexdigest() == body_hash
    assert sha256(repr(rows).encode()).hexdigest() == mark_hash
    return ps, rows


def marked_pairs(rows):
    d = defaultdict(list)
    for i, (x, ys) in enumerate(rows):
        loc = [j for j, v in enumerate(x) if v == "●"]
        for j, (a, b) in enumerate(zip(loc, loc[1:])):
            mid = x[a + 1 : b]
            if mid and clean(mid) == mid and ys[j] != ys[j + 1]:
                d[mid].append((i, j, ys[j], ys[j + 1]))
    return d


def marked_comparisons(d):
    for f, g in combinations(d, 2):
        links = []
        for i, j, a, b in d[f]:
            for h, k, c, later in d[g]:
                if i == h and abs(j - k) > 1 and len({a, b, c, later}) == 3:
                    (x,) = {a, b} & {c, later}
                    links.append((i, j, k, x, int(x == b), int(x == later)))
        if len({r[0] for r in links}) >= 2:
            yield f, g, links


def bridges(t, h=2, cap=4, early=False):
    # 返回一组三种字面标志下的所有见证。锚与中心各有两个槽。
    before = defaultdict(list)
    multi = Counter(t[i : i + h] for i in range(len(t) - h + 1))
    for i in range(h, len(t)):
        a = t[i - h : i]
        if multi[a] < 2:
            continue
        for k in range(1, min(cap, len(t) - i) + 1):
            v = t[i : i + k]
            before[v].append((i - h, i + k, a))
    d = defaultdict(set)
    for j in range(1, len(t) - h):
        z = t[j : j + h]
        if multi[z] < 2:
            continue
        for k in range(1, min(cap, j) + 1):
            x = t[j - k : j]
            if x not in before:
                continue
            for width in range(1, min(cap, len(t) - j - h) + 1):
                y = t[j + h : j + h + width]
                if y not in before or x == y:
                    continue
                centre = (j - k, j + h + width)
                for a, b, f in before[x]:
                    if f == z or not (b <= centre[0] or (not early and centre[1] <= a)):
                        continue
                    for c, e, g in before[y]:
                        if (
                            g == z
                            or f == g
                            or not (e <= centre[0] or (not early and centre[1] <= c))
                            or not (b <= c or e <= a)
                        ):
                            continue
                        p, q = (a, x), (c, y)
                        if f < g:
                            key = (z, f, g)
                            r = (j, p, q, 0)
                        else:
                            key = (z, g, f)
                            r = (j, q, p, 1)
                        d[key].add(r)
    return d


def record_box(r, h=2):
    j, (i, x), (k, y), b = r
    return min(i, k, j - len(y if b else x)), max(
        i + h + len(x), k + h + len(y), j + h + len(x if b else y)
    )


def names(r):
    return frozenset((r[1][1], r[2][1]))


def compare(d, h=2):
    for key, rows in d.items():
        for p, q in combinations(sorted(rows), 2):
            if names(p) & names(q):
                continue
            a, b = record_box(p, h)
            x, y = record_box(q, h)
            if b <= x:
                yield key, p, q, (a, b), (x, y)


def check_wan(folder, tk):
    ps = first.text(original(folder, "万章"))
    for i, t in enumerate(
        [clean("".join(ps))] + [read_notes(folder, k)[0] for k in ("点校", "四库")]
    ):
        counts, res = propose(t)
        print("定版和注本", i, counts)
        assert (
            counts
            == [
                (194, 1004, 1023, 4, 429, 4),
                (196, 1008, 1027, 4, 430, 4),
                (196, 1008, 1027, 4, 418, 4),
            ][i]
        )
        assert all(
            r[0] == ("不", "而")
            and r[1] == ("堯之子", "舜")
            and r[2][0] == "益"
            and r[-1] == (1, 0)
            for r in res
        )
        assert {r[2][1] for r in res} == {
            ("啓" if i == 2 else "啟") + end for end in ("", "曰", "曰吾", "曰吾君")
        }
        assert set(res[0][3]) == {"之", "謳歌"} and set(res[0][-2]) == {
            ("舜", "堯之子"),
            ("禹", "舜之子"),
            ("益", "禹子" if i == 0 else "禹之子"),
        }
        assert "箕山之陰" in t
    if tk:
        for i, x, y in [
            (31, "舜避堯之子", (78, 83)),
            (31, "不之堯之子而之舜", (97, 105)),
            (33, "禹避舜之子", (42, 46)),
            (33, "天下之民從之", (50, 55)),
            (33, "若堯崩之後不從堯之子而從舜也", (56, 70)),
            (33, "益避禹子", (87, 91)),
            (33, "不之益而之啟", (103, 109)),
            (33, "不謳歌益而謳歌啟", (122, 130)),
        ]:
            a = ps[i].index(x)
            assert first.positions(tk, ps[i], a, a + len(x)) == y


def check_book(folder, no):
    ps, rows = read_book(folder, no)
    t = clean("".join(ps))
    cnt, res = propose(t)
    assert not res
    assert (
        cnt
        == {"001": (192, 917, 920, 0, 547, 0), "002": (244, 1331, 1335, 0, 484, 0)}[no]
    )
    print("同一提议器", no, len(ps), len(t), cnt)
    by_mark = marked_pairs(rows)
    cross = list(marked_comparisons(by_mark))
    print("版面辅助", len(by_mark), sum(map(len, by_mark.values())), cross)
    pool = bridges(t)
    pairs = list(compare(pool))
    flips = [r for r in pairs if r[1][-1] != r[2][-1]]
    sizes = (len(pool), sum(map(len, pool.values())), len(pairs), len(flips))
    print("只给汉字", no, sizes, flips[:1])
    if no == "001":
        assert not cross and sizes == (27482, 54118, 29, 12)
        assert "舜讓辟丹朱於南河之南" in ps[16] and "堯子丹朱，舜子商均" in ps[25]
        assert "而卒授舜以天下" in ps[16]
        assert (
            "諸侯朝覲者不之丹朱而之舜，獄訟者不之丹朱而之舜，謳歌者不謳歌丹朱而謳歌舜"
            in ps[16]
        )
        assert "禹亦乃讓舜子，如舜讓堯子。諸侯歸之" in ps[25]
    else:
        assert sizes == (13335, 38203, 10, 1)
        assert flips == [
            (
                ("而朝", "之子", "喪畢"),
                (2467, (2452, "商均"), (2446, "禹"), 0),
                (2594, (2553, "啓"), (2547, "益"), 1),
                (2446, 2470),
                (2547, 2597),
            )
        ]
        assert cross == [
            ("之子", "而朝", [(25, 4, 7, "商均", 1, 0), (27, 4, 13, "啓", 1, 1)])
        ]
        assert "禹辭辟舜之子商均於陽城。天下諸侯皆去商均而朝禹" in ps[25]
        assert "益讓帝禹之子啓，而辟居箕山之陽" in ps[27]
        assert "故諸侯皆去益而朝啓" in ps[27] and "夏后帝啓，禹之子" in ps[28]
        assert "謳歌" not in t
    return ps


def run(folder, tok=None):
    for name, digest in LOCKS.items():
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest
    tk = first.tokenizer(tok) if tok else None
    check_wan(folder, tk)
    for no in BOOKS:
        check_book(folder, no)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
