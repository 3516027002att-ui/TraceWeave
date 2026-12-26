"""从 A Fine Is a Price 的 F 值提议无名的共享时段，随后核印刷端点。
python -B -X utf8 check_fine_links.py fine.pdf [tokenizer.json]
有意隐去比较的排版顺序和组名。已读过材料，不能据此报告未知文本性能。
"""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, isqrt
from pathlib import Path
import re
from sys import argv

from check_fine_anova import table, predict

TEST = re.compile(r"F\((\d+), (\d+)\) 5 (\d*\.\d+),")
ROLE = re.compile(r"Block (\d) versus block (\d): F\(1, 75\) 5 (\d+\.\d+),")


def read_numbers(pages):
    sets = defaultdict(list)
    for page in pages:
        for a, b, value in TEST.findall(page):
            sets[int(a), int(b)].append(Q(value))
    # 仅按自由度和组的大小提议。至少四个对象且每一对比较一次。
    for df, group in sets.items():
        k = (1 + isqrt(1 + 8 * len(group))) // 2
        if df[0] == 1 and k >= 4 and comb(k, 2) == len(group):
            yield k, tuple(sorted(group))


def sqrt_sum_ge(a, b, c):
    """对非负有理数精确检查 sqrt(a)+sqrt(b) >= sqrt(c)。"""
    assert min(a, b, c) >= 0
    return a + b >= c or 4 * a * b >= (c - a - b) ** 2


def sqrt_sum_le(a, b, c):
    assert min(a, b, c) >= 0
    return a + b <= c and 4 * a * b <= (c - a - b) ** 2


def triple(vals, eps):
    """三条一维距离允许末位误差。按显示数排序，区间等宽，非负截断。"""
    a, b, c = sorted(vals)
    return sqrt_sum_le(max(0, a - eps), max(0, b - eps), c + eps) and sqrt_sum_ge(
        a + eps, b + eps, max(0, c - eps)
    )


def propose(k, values, eps=Q(1, 200)):
    # 唯一的输入为无序值，不含时段、行号、p 值、真值或文本位置。
    # 同值仍按不同项对待。相对顺序不作为接法证据。
    ids = range(len(values))
    ts = {
        frozenset(t)
        for t in combinations(ids, 3)
        if triple([values[i] for i in t], eps)
    }
    if k < 5 or len(ts) != comb(k, 3):
        return ts, None
    share = {frozenset(p) for t in ts for p in combinations(t, 2)}
    stars = {
        frozenset(s)
        for s in combinations(ids, k - 1)
        if all(frozenset(p) in share for p in combinations(s, 2))
    }
    # 仅在必要的计数与关联条件均成立时返回候选。尚未证明存在共同坐标。
    if (
        len(stars) != k
        or any(sum(i in s for s in stars) != 2 for i in ids)
        or any(len(x & y) != 1 for x, y in combinations(stars, 2))
    ):
        return ts, None
    return ts, stars


def anchor_counts(k):
    """五个匿名对象。给出一枚端点词只说明哪个比较含这个名字，不给端点次序。"""
    names = range(k)
    marks = [(i, j) for i in names for j in names if i != j]
    alternatives = []
    for p in permutations(names):
        if p == tuple(names):
            continue
        alternatives.append(
            sum(1 << m for m, (i, j) in enumerate(marks) if i not in (p[i], p[j]))
        )
    # 只在二十个标记中查到首次有解的层为止，按换名的全部反例比对。
    result = []
    for size in range(k + 1):
        keep = []
        for sample in combinations(range(len(marks)), size):
            mask = sum(1 << j for j in sample)
            if all(mask & bad for bad in alternatives):
                keep.append(sample)
        result.append(len(keep))
        if keep:
            break
    assert result == [0, 0, 0, 0, 0, 1920]
    print("每个原词只给一个端点，依次留0至5枚的充分组数", result)
    # 给一整对时的另一种费用。
    edges = list(combinations(names, 2))
    both = [
        sum(1 << marks.index((i, j)) for i, j in ((a, b), (b, a))) for a, b in edges
    ]
    counts = [
        sum(all(sum(m) & bad for bad in alternatives) for m in combinations(both, z))
        for z in range(4)
    ]
    assert counts == [0, 0, 0, 80]
    print("按完整端点对计费，依次留0至3对的充分组数", counts)


def verify_text(page, values, k, ts, stars):
    ordered = ROLE.findall(page)
    raw = {Q(s): frozenset((i, j)) for i, j, s in ordered}
    assert len(raw) == len(values) == comb(k, 2)
    names = sorted(set().union(*raw.values()))
    assert len(names) == k and set(raw) == set(values)
    labels = [raw[v] for v in values]
    truth = {
        frozenset(i for i, edge in enumerate(labels) if name in edge) for name in names
    }
    assert stars == truth
    assert {
        frozenset(t)
        for t in combinations(range(len(values)), 3)
        if len(set().union(*(labels[i] for i in t))) == 3
    } == ts
    edges = {pair: val for val, pair in raw.items()}

    def broken(named):
        return {
            "".join(group)
            for group in combinations(names, 3)
            if not triple(
                [named[frozenset(p)] for p in combinations(group, 2)], Q(1, 200)
            )
        }

    assert not broken(edges)
    a, b = frozenset("35"), frozenset("45")
    edges[a], edges[b] = edges[b], edges[a]
    assert broken(edges) == {"135", "145", "235", "245"}
    print("对换时段身份后不相容的时段三元组", sorted(broken(edges)))
    print(
        "查回原文后按时段排列的匿名关联",
        [[float(values[i]) for i in sorted(s)] for s in sorted(stars, key=sorted)],
    )
    assert Counter(len(x & y) for x, y in combinations(stars, 2)) == {1: 10}


def tokens(page, path):
    from check_hu import checked
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(checked(path, 2)))
    e = tk.encode(page, add_special_tokens=False)
    assert len(e.ids) == 994
    marks = [
        tuple(e.char_to_token(m.start(j)) for j in (1, 2, 3))
        for m in ROLE.finditer(page)
    ]
    assert len(marks) == 10 and marks[-2:] == [(709, 713, 726), (742, 746, 759)]
    assert [m[1] + m[2] for m in ROLE.finditer(page)] == [
        i + j for i, j in combinations("12345", 2)
    ]
    print("每一对的两处时段名和F起点", marks)
    for before, after, index in [
        ("26.99", "26.98", 595),
        ("97.35", "97.36", 561),
        ("35.14", "35.13", 663),
        ("83.44", "83.43", 492),
    ]:
        assert page.count(before) == 1
        changed = tk.encode(page.replace(before, after), add_special_tokens=False)
        assert [
            i for i, (u, v) in enumerate(zip(e.ids, changed.ids, strict=True)) if u != v
        ] == [index]
        if index == 595:
            assert (e.ids[index], changed.ids[index]) == (24, 23)

    def change(before, after):
        assert page.count(before) == 1
        return before, after

    for edits, indices in [
        (
            [
                change("3 versus block 5:", "4 versus block 5:"),
                change("4 versus block 5:", "3 versus block 5:"),
            ],
            {709, 742},
        ),
        ([change("0.54,", "0.53,"), change("0.53,", "0.54,")], {729, 762}),
    ]:
        lookup = dict(edits)
        varied = re.sub("|".join(map(re.escape, lookup)), lambda m: lookup[m[0]], page)
        altered = tk.encode(varied, add_special_tokens=False).ids
        assert {
            i for i, (u, v) in enumerate(zip(e.ids, altered, strict=True)) if u != v
        } == indices
        assert Counter(altered) == Counter(e.ids)
        print("仅变原生位置", sorted(indices))


def conflict(page, sizes, weekly):
    """只给两两F的配对和总体F，先不交付原始数据或分项p值。"""
    original = {i + j: Q(v) for i, j, v in ROLE.findall(page)}
    wrong = {**original, "23": Q("26.98")}
    eps = Q(1, 200)
    pooled = Q(
        TEST.search(page[page.index("significant effect exists for blocks") :])[3]
    )
    assert pooled == Q("41.83")
    assert abs(sum(wrong.values()) / 10 - pooled) < eps
    graph = propose(5, tuple(original.values()))
    assert graph == propose(5, tuple(wrong.values())) and graph[1] is not None
    for t in combinations("12345", 3):
        assert triple([wrong[i + j] for i, j in combinations(t, 2)], eps)
    # 任意实数坐标的闭环经加符号后总长为零。开方时向外取整保护舍入余地。
    scale = 10**6
    ring = ("15", "25", "23", "13")
    bounds = []
    for edge in ring:
        lo, hi = (wrong[edge] - eps) * scale**2, (wrong[edge] + eps) * scale**2
        assert lo.denominator == hi.denominator == 1
        bounds.append((isqrt(lo.numerator), isqrt(hi.numerator) + 1))
    gaps = []
    for signs in product((-1, 1), repeat=3):
        left, right = map(
            sum,
            zip(
                *[
                    (a, b) if s == 1 else (-b, -a)
                    for (a, b), s in zip(bounds, (1,) + signs, strict=True)
                ],
                strict=True,
            ),
        )
        assert left > 0 or right < 0
        gaps.append(max(left, -right))
    assert min(gaps) == 181
    # 有理数见证以万分之一为单位，顺序为五个时段，首项平移到0。
    repairs = {
        "15": ("97.36", (0, 39396, 91343, 105974, 98673)),
        "25": ("35.13", (0, 39396, 91343, 105974, 98668)),
        "23": ("26.99", (0, 39392, 91346, 105973, 98668)),
        "13": ("83.43", (0, 39392, 91338, 105973, 98668)),
    }
    assert set(repairs) == set(ring)
    compatible = []
    fs = predict(sizes, weekly)[7:17]
    for e, (fix, x) in repairs.items():
        candidate = {**wrong, e: Q(fix)}
        assert abs(candidate[e] - wrong[e]) == Q(1, 100)
        # 反向移动不能修好冲突。逐一核查对全部八种符号均不包含零。
        failed = {**wrong, e: 2 * wrong[e] - candidate[e]}
        for tail in product((-1, 1), repeat=3):
            left = right = 0
            for name, s in zip(ring, (1,) + tail, strict=True):
                a = isqrt(int((failed[name] - eps) * scale**2))
                b = isqrt(int((failed[name] + eps) * scale**2)) + 1
                left += a if s > 0 else -b
                right += b if s > 0 else -a
            assert left > 0 or right < 0
        exact = {
            i + j: Q((x[int(i) - 1] - x[int(j) - 1]) ** 2, 10**8)
            for i, j in combinations("12345", 2)
        }
        assert max(abs(exact[k] - v) for k, v in candidate.items()) < eps
        assert abs(sum(exact.values()) / 10 - pooled) < eps
        if all(abs(candidate[row[0][-3::2]] - Q(row[-1])) < eps for row in fs):
            compatible.append(e)
    assert compatible == ["23"]
    print("全部三项检查通过，四边闭环最小缺口至少", min(gaps), "/", scale)
    print("保住总体、改一个末位的可行位置", ring, "指定周表复算吻合", compatible)


def controls():
    # 四点正方形图的环长距离，三点均可上直线，整体不行。
    side = [(0, 1), (1, 2), (2, 3), (3, 0)]
    dist = {frozenset(p): 1 for p in side}
    dist.update({frozenset(p): 2 for p in [(0, 2), (1, 3)]})
    assert all(
        triple([dist[frozenset(p)] ** 2 for p in combinations(t, 2)], 0)
        for t in combinations(range(4), 3)
    )
    # 0,2固定在0和2，1和3均被迫在1，违背两者距离为2。
    assert dist[frozenset((1, 3))] == 2

    # Bloom 反例，长度本身都不同。保住长度，改变哪些边共用端点。
    def edges(points):
        return {j - i: {i, j} for i, j in combinations(points, 2)}

    x = edges([0, 1, 4, 10, 12, 17])
    y = edges([0, 1, 8, 11, 13, 17])
    assert len(x) == 15 and x.keys() == y.keys()
    assert x[1] & x[4] and not y[1] & y[4]
    assert propose(6, tuple(Q(k * k) for k in x), Q(0))[1] is None


def check(path, tk=None):
    pages, sizes, weekly = table(path)
    ((k, values),) = read_numbers(pages)
    ts, stars = propose(k, values)
    assert k == 5 and len(ts) == 10 and len(stars) == 5
    assert sorted(set().union(*ts)) == list(range(10))
    # 不用额外的原文线索，复核一个与顺序无关的输入排列。
    rev = tuple(reversed(values))
    ts2, stars2 = propose(k, rev)
    for sets, other in [(ts, ts2), (stars, stars2)]:
        assert {frozenset(values[i] for i in t) for t in sets} == {
            frozenset(rev[i] for i in t) for t in other
        }
    verify_text(pages[16], values, k, ts, stars)
    # 数值可行性由周表算出的一组共同均值作证。它们是同一模型下的构造。
    fs = predict(sizes, weekly)[7:17]
    assert all(
        abs(Q(v) - Q(x)) < Q(1, 200)
        for x, v in zip(values, sorted(row[-1] for row in fs), strict=True)
    )
    first = [(Q(x) * 10 + Q(1, 2)) // 1 * Q(1, 10) for x in values]
    ts3, stars3 = propose(k, first, Q(1, 20))
    assert stars3 is None and first.count(Q(1, 2)) == 2
    assert len(ts3) == 14
    print("从已印刷值再作十进制四舍五入至一位，候选三元组", len(ts3), "匿名关系留空")
    if tk:
        tokens(pages[16], tk)
    conflict(pages[16], sizes, weekly)
    anchor_counts(k)
    controls()


if __name__ == "__main__":
    if len(argv) not in (2, 3):
        raise SystemExit(
            "用法  python -B -X utf8 check_fine_links.py fine.pdf [tokenizer.json]"
        )
    check(*map(Path, argv[1:]))
