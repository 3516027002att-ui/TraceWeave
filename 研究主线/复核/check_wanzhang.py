"""定版诗、正文和两份朱注。只核明写的字、可复现的读数和有限反例。
python -B -X utf8 check_wanzhang.py 原件目录 [tokenizer.json]
首次文件名约定和固定版本见配套文稿。原件可在目录中以 oldid.html 命名。
"""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import re
import sys

from bs4 import BeautifulSoup
import propose_wanzhang as first

HERE = Path(__file__).resolve().parent

LOCKS = {
    "万章上提议-查诗前.md": "1de8aa36fdbe47aa1bf01df7974ce8d39627cf530107b7cc6134822e4012c123",
    "万章上故曰-查本章注文前.md": "9427fbb35aed59c542a8f2fdb2690d4039db44c40e14dac437129d91bf75c9e8",
    "propose_wanzhang.py": "c7a8831b02ecf9950674a49082a38a2bb898166ce6fe3832e4ac4721e42405d2",
}
SOURCES = {
    "万章": (2636998, "wanzhang_dev", first.BODY),
    "南山": (
        8738272,
        "shinanshan",
        "2bfe27c8f3666853f7d4e83c232808872b51586e36e110ee809fb19b2e9dfb5a",
    ),
    "北山": (
        8738371,
        "shibeishan",
        "7bf755711c935679f727966c2f242635c309bb0100d1c980741115f48e65245b",
    ),
    "雲漢": (
        8738422,
        "shiyunhan",
        "27bfff5c27e6061a9a6323da85448ab9e2707f6ed4c369356357326cd0968353",
    ),
    "下武": (
        8738407,
        "shixiawu",
        "ccb73e8290097550800cc3172f3a864bb00f855d072d76c418c7f3ea0610669a",
    ),
    "伐柯": (
        8738322,
        "shifake",
        "f92c0dcc67d60527ce5657ad10607088967bf46ac4163903d0e59f4a881fee94",
    ),
    "点校": (
        14099886,
        "mengzhu9",
        "a0a704a14de053eb893d539d8c5e43a983517117cfe762266219be84aa1f879f",
    ),
    "四库": (
        14085995,
        "mengsiku5",
        "f0d1d56ed86be9e554fec9e947c75d92539e4fb74354a3d426ace8185e634dd2",
    ),
}


def original(folder, key):
    number, stem, _ = SOURCES[key]
    by_id = folder / (str(number) + ".html")
    return by_id if by_id.exists() else folder / f"openo1_{stem}_20261221.html"


def body(folder, key):
    html = original(folder, key).read_text(encoding="utf8")
    return BeautifulSoup(html, "html.parser").select_one(".mw-parser-output")


def clean(s):
    return "".join(first.HAN.findall(s))


def read_poems(folder):
    books = {}
    for title in list(SOURCES)[1:6]:
        e = body(folder, title)
        for node in e.select("sup,.reference,.mw-editsection,.licenseContainer"):
            node.decompose()
        rows = [
            t.get_text(strip=True)
            for t in e.select(":scope > dl > dd")
            if not t.get_text(strip=True).startswith("《")
        ]
        pre = e.select_one("p").get_text(strip=True)
        assert sha256("\n".join([pre] + rows).encode()).hexdigest() == SOURCES[title][2]
        if title == "雲漢":
            # 全诗八章，每章正文分两段 dd。
            assert len(rows) == 16
            rows = [a + b for a, b in zip(rows[::2], rows[1::2], strict=True)]
        books[title] = rows
        if title == "北山":
            assert "養其父母" in pre and "養" not in "".join(rows)
    assert [len(r) for r in books.values()] == [4, 6, 8, 6, 2]
    return books


def read_notes(folder, key):
    e = body(folder, key)
    raw = "\n".join(q.get_text(strip=True) for q in e.select(":scope > p"))
    assert sha256(raw.encode()).hexdigest() == SOURCES[key][2]
    ps = [re.sub("〈[^〈〉]*〉", "", p) for p in raw.splitlines()]
    assert "〈" not in "".join(ps) and "〉" not in "".join(ps)
    s = clean("".join(ps))
    s = s[s.index("萬章問曰") :].split("萬章章句下")[0]
    return s, ps, raw


def fragments(rows):
    # 一律不跨标点和章。切忌把整页及注文当诗句。
    return {
        r[i:j]
        for t in rows
        for r in first.HAN.findall(t)
        for i in range(len(r))
        for j in range(i + 1, len(r) + 1)
    }


def gaps(s, words):
    # 不在底本，所有非空真连续子串都在。限至少 3 字。
    for k in range(3, max(map(len, words)) + 2):
        for a, x in first.words(s, k).items():
            if x not in words and x[1:] in words and x[:-1] in words:
                yield a, x


def anchors(pattern, words):
    seq = [x for x in words if len(x) == len(pattern)]
    assert seq
    ds = {
        frozenset(
            i for i, (ch, y) in enumerate(zip(pattern, x, strict=True)) if ch != y
        )
        for x in seq
    }
    out = []
    for k in range(len(pattern) + 1):
        for loc in combinations(range(len(pattern)), k):
            u = set(loc)
            if all(u & e for e in ds) and all(any(e & u == {i} for e in ds) for i in u):
                out.append(loc)
    return out


def nearest(t, books):
    # 与同章的等长连续汉字比。只报最小汉明距离，不由此认定转引关系。
    n = len(t)
    scored = []
    for title, stanzas in books.items():
        for i, stanza in enumerate(stanzas, 1):
            u = clean(stanza)
            for j in range(len(u) - n + 1):
                s = u[j : j + n]
                scored.append(
                    (sum(a != b for a, b in zip(s, t, strict=True)), title, i, j, s)
                )
    best = min(scored)[0]
    return [r for r in scored if r[0] == best]


def checks(ps, books):
    qs = list(first.quotes(ps))
    assert (len(qs), sum(bool(x[3]) for x in qs)) == (38, 8)
    hits = first.propose(ps)
    assert [len(first.propose(ps, k)) for k in (2, 3, 4)] == [4, 2, 0]
    assert hits == [
        (20, 31, 21, 29, "莫非王", "土", "事"),
        (20, 41, 21, 29, "莫非王", "臣", "事"),
    ]
    tests = [
        (i, j, clean(x))
        for i, j, b, t, x in qs
        if "詩" in t or any(z == i and j <= r < b for _, _, z, r, *_ in hits)
    ]
    assert len(tests) == 5
    for (i, j, x), expected in zip(
        tests,
        [
            (1, "南山", 3),
            (1, "北山", 2),
            (7, "北山", 2),
            (0, "雲漢", 3),
            (1, "下武", 3),
        ],
        strict=True,
    ):
        best = nearest(x, books)
        assert {b[:3] for b in best} == {expected}
        print("同章等长核字", i, j, x, best)
    rows = sum(books.values(), [])
    w = fragments(rows)
    missing = [(i, a, x) for i, p in enumerate(ps) for a, x in gaps(p, w)]
    assert missing == [(5, 6, "則不得"), (7, 8, "則不得"), (21, 30, "非王事")]
    assert [
        x
        for x in missing
        if any(
            i == x[0] and a <= x[1] and x[1] + len(x[2]) <= b for i, a, b, _, _ in qs
        )
    ] == [missing[-1]]
    north = books["北山"]
    f = fragments(north)
    assert {"莫非王", "王事", "獨賢", "莫非王土", "莫非王臣"} <= f and "非王事" not in f
    assert anchors("非王事", f) == anchors("非王事", w) == [(0, 2)]
    assert anchors("莫非王事", w) == [(0, 3), (1, 3), (2, 3)]
    assert anchors("莫非王事", fragments([clean(x) for x in rows])) == [(0, 3), (1, 3)]
    # 单字同章的反例，实际横跨句子、引语与诗篇。
    pool = set(ps[21]) & set(clean("".join(north)))
    loc = {c: {i for i, t in enumerate(north) if c in t} for c in pool}
    errors = [
        z
        for z in combinations(sorted(pool), 3)
        if not set.intersection(*(loc[c] for c in z))
        and all(loc[a] & loc[b] for a, b in combinations(z, 2))
    ]
    assert errors == [("不", "我", "靡"), ("不", "王", "靡")]
    print("所有连续缺口", missing, "单字同章误报", errors)
    return missing


def joins(s, cap=8):
    index = defaultdict(list)
    for j, c in enumerate(s):
        have = None
        fork = None
        for k in range(1, min(cap, j) + 1):
            h = s[j - k : j]
            # 每次都只从当前短串以外的前文借字。
            loc = [i for i in index[h] if i < j - k]
            if not loc:
                break
            after = {s[i] for i in loc}
            if c in after:
                have = (h + c, [i for i in loc if s[i] == c])
            elif len(after) > 1:
                fork = (h, "".join(s[i] for i in loc), loc)
        if have and fork:
            h, old, xs = fork
            yield j, h, old, c, have[0], xs, have[1]
        for k in range(1, min(cap, j) + 1):
            index[s[j - k : j]].append(j)


def local_sources(books):
    # 对每次出现的“王”，查左一格和右一格；# 为当句边缘。
    north = books["北山"]
    obs = []
    for i, row in enumerate(north, 1):
        for word in first.HAN.findall(row):
            z = "#" + word + "#"
            obs.extend(
                (i, z[j - 1], z[j + 1]) for j in range(1, len(z) - 1) if z[j] == "王"
            )
    assert obs == [
        (1, "#", "事"),
        (2, "非", "土"),
        (2, "非", "臣"),
        (3, "#", "事"),
        (5, "或", "事"),
    ]
    expected = {(a, b) for _, a, b in obs}

    def reconstruct(labels):
        return {
            (a, r)
            for k, (_, a, _) in zip(labels, obs, strict=True)
            for u, (_, _, r) in zip(labels, obs, strict=True)
            if k == u
        }

    assert ("非", "事") in reconstruct([0] * 5) - expected
    ok = [
        idx
        for idx in product((0, 1), repeat=len(obs))
        if idx[0] == 0 and reconstruct(idx) == expected
    ]
    assert ok == [(0, 1, 1, 0, 0)]
    assert len({(a, b) for _, a, b in obs}) == 4
    print("同一字的不同出现", obs, "可保左右的两类", ok)


def versions(ps, ts, raw):
    forks = []
    for t in ts:
        a = list(joins(t))
        b = [r for r in a if len(r[1]) >= 3]
        print("连写", len(t), len(a), Counter(len(r[1]) for r in b))
        assert len(b) == 9 and b == [r for r in joins(t, 16) if len(r[1]) >= 3]
        forks.append([r[1:5] for r in b])
        assert [r for r in b if r[1] == "莫非王"] == [
            (1093, "莫非王", "土臣", "事", "王事", [1043, 1051], [1080])
        ]
        sizes = []
        for m in re.finditer("故曰", t):
            q = t[m.end() :]
            n = 0
            while n < len(q) and q[: n + 1] in t[: m.start()]:
                n += 1
            sizes.append(n)
        assert sizes == [13, 9, 2]
    assert forks[0] == forks[1] == forks[2]
    t = ts[0]

    def watch(s):
        return [h[1:5] for h in joins(s) if h[1] == "莫非王"]

    assert watch(t) == watch(t.replace("非是之謂也", "正是之謂也"))
    for z in [
        t.replace("此莫非王事", "此皆王事"),
        t.replace("此莫非王事", "此莫非王臣"),
        t.replace("勞於王事", "勞於公務"),
        clean("".join(ps[:20] + [ps[21], ps[20]] + ps[22:])),
    ]:
        assert not watch(z)
    assert not first.propose(ps[:20] + [ps[20] + ps[21]] + ps[22:])
    assert not first.propose([clean("".join(ps))])
    print("三个版本共有的长串候选", forks[0])
    for r in raw:
        h = clean("".join(re.findall("〈([^〈〉]*)〉", r)))
        for word in (
            "非謂天子可臣其父也",
            "而非真無遺民也",
            "不能令上必用之",
            "舜為天人所受是因舜之行與事而示之以與之之意也",
            "民之歸舜如此則天與之可知矣",
        ):
            assert word in h
        assert re.search(
            r"天與之人與之故曰天子不能以天下與人〈治去聲〉舜相堯",
            re.sub("[^一-鿿〈〉]", "", r),
        )


def run(folder, tok=None):
    for name, digest in LOCKS.items():
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest
    ps = first.text(original(folder, "万章"))
    books = read_poems(folder)
    checks(ps, books)
    local_sources(books)
    main, views, raw = zip(
        *(read_notes(folder, k) for k in ("点校", "四库")), strict=True
    )
    print("两份去注文的原版式提议", *[first.propose(v) for v in views])
    assert all(not first.propose(v) for v in views)
    versions(ps, [clean("".join(ps)), *main], raw)
    if tok:
        tk = first.tokenizer(tok)
        for i, span, pair in [
            (20, "莫非王臣", (39, 42)),
            (21, "非王事", (27, 30)),
            (21, "非是之謂也", (7, 12)),
            (21, "勞於王事而不得養父母也", (13, 22)),
            (21, "是周無遺民也", (95, 101)),
            (23, "天子不能以天下與人", (6, 11)),
            (27, "天不言，以行與事示之而已矣", (5, 16)),
            (29, "天不言，以行與事示之而已矣", (74, 85)),
            (30, "薦之於天而天受之", (5, 13)),
            (31, "是天受之", (12, 15)),
            (31, "是民受之也", (27, 32)),
            (31, "天子不能以天下與人", (44, 49)),
        ]:
            a = ps[i].index(span)
            assert first.positions(tk, ps[i], a, a + len(span)) == pair
        z = tk.encode(ps[21], add_special_tokens=False)
        assert z.offsets[27] == (29, 31)
        print("第 21 段第 27 枚含有", ps[21][slice(*z.offsets[27])])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
