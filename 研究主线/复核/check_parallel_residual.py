"""《小取》两种字面续法。只核字位、选取次序和极小反例，不调用语言模型。

python -B -X utf8 check_parallel_residual.py xiao.html [tokenizer.json]
版本与 check_xiao.py 相同。无参数只核短构造。相对位置和全文位置均从零计。
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from sys import argv


def cuts(a, c, empty=False):
    """保留非空公共部分，两个变化块可按参数允许其中一方为空。"""
    if a == c:
        return
    n = min(len(a), len(c))
    for left in range(n + 1):
        if a[:left] != c[:left]:
            break
        for r in range(n - left + 1):
            if a[len(a) - r :] != c[len(c) - r :]:
                break
            if left + r and (empty or left + r < n):
                yield a[left : len(a) - r], c[left : len(c) - r]


def exchange(b, x, y):
    for j in range(len(b) - len(x) + 1):
        if b.startswith(x, j):
            yield b[:j] + y + b[j + len(x) :]


def delta(a, b, c, d):
    v = Counter(a + d)
    v.subtract(b + c)
    return +v, -v


def subsequence(x, y):
    it = iter(y)
    return all(ch in it for ch in x)


def forbidden(d, candidates):
    """对短串穷举。返回不能在任何单一预测里同时保序匹配的极小字位组。"""
    if not candidates:
        raise ValueError("未生成预测")
    out = []
    for k in range(1, len(d) + 1):
        for pos in combinations(range(len(d)), k):
            if any(set(prev).issubset(pos) for prev in out):
                continue
            obs = "".join(d[i] for i in pos)
            if not any(subsequence(obs, q) for q in candidates):
                out.append(pos)
    return out


def admits(q, d, pos, gaps):
    """只观察给定字位的字和次序。另可声明起始、末尾或相邻字之间的空隙。"""
    for dst in combinations(range(len(q)), len(pos)):
        m = dict(zip(pos, dst, strict=True))
        m[-1], m[len(d)] = -1, len(q)
        if all(d[j] == q[m[j]] for j in pos) and all(
            m[i + 1] == m[i] + 1 for i in gaps
        ):
            return True
    return False


def short_tests():
    assert forbidden("非非", {"非"}) == [(0, 1)]
    assert forbidden("不必同", {"必不同"}) == [(0, 1)]
    assert forbidden("甲乙", {"甲", "乙"}) == [(0, 1)]
    assert forbidden("止出門也", {"非止出門也"}) == []
    assert delta("甲文", "甲不必同", "乙文", "乙必不同") == ({}, {})
    # 两种切法在原文中真实可行，且给出一份预测。
    q = [t for x, y in cuts("問人之病", "惡人之病") for t in exchange("問人也", x, y)]
    assert q == ["惡人也"] * 2
    assert forbidden("非惡人也", set(q)) == [(0,)]


@dataclass(frozen=True)
class Triple:
    key: tuple[int, int]
    a: str
    b: str
    c: str
    options: tuple
    forecasts: frozenset


def propose(key, a, b, c, empty):
    """不接收第四块、其长度、其后文字或任何其他整篇统计。"""
    opts = tuple(cuts(a, c, empty))
    return Triple(
        key, a, b, c, opts, frozenset(z for x, y in opts for z in exchange(b, x, y))
    )


def prior_route(p, d0, t):
    """仅使用较早的完整例和当前三块。三个返回值依次供三道筛选计数。"""
    ab = set(cuts(p.a, t.a))
    ac = ab.intersection(cuts(p.c, t.c))
    abc = {(x, y) for x, y in ac if x in p.b and y in t.b}
    more = {z for x, y in abc for z in exchange(d0, x, y)}
    return bool(ab), bool(ac), frozenset(abc), frozenset(more)


def scan(ps, comma=True, empty=True):
    from check_xiao import HAN

    totals = Counter()
    opened, frozen, original = [], {}, {}
    # 先按段内汉字块切好。第四块只在预测列表封存后交给核对步骤。
    for n, p in enumerate(ps):
        ms = list(HAN.finditer(p))
        for i in range(len(ms) - 3):
            if comma and any(
                p[ms[j].end() : ms[j + 1].start()] != "，" for j in (i, i + 2)
            ):
                continue
            t = propose((n, i), *(m[0] for m in ms[i : i + 3]), empty)
            if not t.options:
                continue
            totals["组"] += 1
            totals["切法"] += len(t.options)
            if not t.forecasts:
                continue
            totals["三块可提"] += 1
            for prev, d0 in opened:
                if prev.key[0] == n and prev.key[1] + 4 > i:
                    continue
                u, v, common, extra = prior_route(prev, d0, t)
                totals["首块"] += u
                totals["首三"] += v
                totals["再核第二块"] += bool(common)
                if common:
                    frozen[prev.key, t.key] = (common, extra, t.forecasts)
            d = ms[i + 3][0]
            opened.append((t, d))
            # 复现第一轮需在后半句看到同一变化的计数。另外两列不限这一条件。
            anchored = any(x in t.b and y in d for x, y in t.options)
            totals["可对"] += anchored
            totals["等框"] += d in t.forecasts
            if anchored:
                original[t.key] = d in t.forecasts
            for z in t.forecasts:
                assert delta(t.a, t.b, t.c, d) == delta("", z, "", d)
    return totals, frozen, dict((t.key, d) for t, d in opened), original


def corpus(ps):
    from check_xiao import edit

    expected = {
        (True, False): (39, 70, 13, 10, 2),
        (False, False): (84, 145, 18, 10, 2),
        (True, True): (43, 84, 25, 23, 6),
        (False, True): (88, 174, 38, 23, 6),
    }
    base = {}
    for (comma, empty), counts in expected.items():
        z, f, d, hit = scan(ps, comma, empty)
        print("逗号", comma, "允许空串", empty, dict(z))
        assert tuple(z[k] for k in ("组", "切法", "三块可提", "可对", "等框")) == counts
        if comma:
            base[empty] = (hit, f)
        else:
            assert (hit, f) == base[empty]
        if empty:
            assert (z["首块"], z["首三"], z["再核第二块"]) == (
                10 if comma else 101,
                3,
                2,
            )
    assert base[False][0] == {
        (14, 18): True,
        (14, 23): True,
        (17, 4): False,
        (17, 8): False,
        (17, 12): False,
        (17, 14): False,
        (17, 16): False,
        (18, 0): False,
        (18, 4): False,
        (19, 5): False,
    }
    _, f, d, _ = scan(ps)
    assert set(f) == {((12, 3), (12, 7)), ((15, 8), (15, 12))}
    for (key, goal), (common, prior, local) in sorted(f.items()):
        actual = d[goal]
        assert prior == {actual} and actual not in local
        print(key, goal, sorted(common), sorted(local), sorted(prior), actual)
        pos = forbidden(actual, local)
        print("按包含极小的正面差异", pos)
        if goal == (12, 7):
            assert pos == [(0,), (5,), (6,)] and len(local) == 6
            alt = actual.replace("不必", "必不")
            assert delta("", actual, "", alt) == ({}, {})
            assert forbidden(actual, {alt}) == [(5, 6)]
            for change in (alt, "其所以取之未必同", "其所以取之必同", "無"):
                altered = scan(edit(ps, 12, {10: change}))[1]
                assert altered[key, goal] == f[key, goal]
        else:
            assert not pos and len(local) == 5
            assert all("非" in w for w in local) and "非" not in actual
            assert not any(admits(w, actual, (0, 1), (-1, 0)) for w in local)
            for gap in (-1, 0):
                assert any(admits(w, actual, (0, 1), (gap,)) for w in local)
            for j in range(len(actual)):
                full = [g for g in (-1, len(actual) - 1) if j in (g, g + 1)]
                assert any(admits(w, actual, (j,), full) for w in local)
    assert (
        scan(["".join(ch for ch in p if "一" <= ch <= "鿿") for p in ps], False)[0][
            "组"
        ]
        == 0
    )


def tokens(ps, path):
    from tokenizers import Tokenizer
    from check_xiao import HAN, edit

    if (
        sha256(path.read_bytes()).hexdigest()
        != "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    ):
        raise ValueError("分词器版本不符")
    tk = Tokenizer.from_file(str(path))

    def locate(pars, i, j):
        full = "\n".join(pars)
        off = sum(len(p) + 1 for p in pars[:i])
        a, b = list(HAN.finditer(pars[i]))[j].span()
        enc = tk.encode(full, add_special_tokens=False)
        hit = [
            (k, full[u:v])
            for k, (u, v) in enumerate(enc.offsets)
            if v > off + a and u < off + b
        ]
        print(i, j, off + a, off + b, hit)
        return dict(hit), enc.ids

    assert locate(ps, 12, 6)[0][262] == "不必"
    h, ids = locate(ps, 12, 10)
    assert h[285] == "不必" and h[286] == "同" and len(ids) == 1084
    assert locate(ps, 17, 11)[0][932] == "非"
    assert locate(ps, 15, 15)[0][704] == "出門"
    h, other = locate(edit(ps, 12, {10: "其所以取之必不同"}), 12, 10)
    assert h[285] == "必" and h[286] == "不同"
    assert [j for j, (a, b) in enumerate(zip(ids, other, strict=True)) if a != b] == [
        285,
        286,
    ]


if __name__ == "__main__":
    if not __debug__ or len(argv) > 3:
        raise SystemExit(__doc__)
    short_tests()
    if len(argv) > 1:
        from check_xiao import read

        paragraphs = read(Path(argv[1]))
        corpus(paragraphs)
        if len(argv) > 2:
            tokens(paragraphs, Path(argv[2]))
    print("OK")
