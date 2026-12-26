"""一次小型静态复核。只读 Hu 等同一版 PDF 与 Rmd，不运行 R 或模型。
python -B -X utf8 check_evidence_sample.py manuscript.pdf manuscript.rmd
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path
from sys import argv

from check_hu_display import inspect_pdf, proposal, source


def states(n, p):
    for bits in product((False, True), repeat=n):
        yield frozenset(i for i, bit in enumerate(bits) if bit), p**sum(bits) * (1-p)**(n-sum(bits))


def nested(p):
    # 两份样本取交。四个入口上的三组相交见证，加一组无替代的对照。
    families = [
        [{0, 1}, {1, 2}, {2, 3}],
        [{0, 1}],
        [{0}, {2, 3}],
    ]
    for j, certs in enumerate(families):
        u = d = loss = upper = F(0)
        for a, pa in states(4, p):
            known = [w for w in certs if w <= a]
            if not known:
                u += pa
                continue
            conditional = sum(pb for b, pb in states(4, p)
                              if not any(w <= (a & b) for w in certs))
            # 只登记前两份已知证明时，再抽薄所失只会更多。
            partial = sum(pb for b, pb in states(4, p)
                          if not any(w <= b for w in known[:2]))
            assert conditional <= partial
            d += pa * conditional
            upper += pa * partial
            loss += pa * (1 - p**len(known[0]))
        assert (d == p**2*u) == (j == 1)
        assert d >= p**2*u and d <= upper <= loss
        print("四入口", j, "预期遗漏、抽薄损失、用两份和一份的上界", u, d, upper, loss)
    # 共用一项的两份证据。错当相互独立会低估全失的机会。
    actual = 1 - p * (1-(1-p)**2)
    wrong = (1-p**2)**2
    assert actual == F(29, 125) and wrong == F(81, 625) and actual > wrong
    # 与本次抽到几条路线无关。缺两条外侧路线时，单独补一条不涨分。
    paths = [{0, 1}, {0}, {1}]
    for i in (1, 2):
        assert not paths[0].isdisjoint(paths[i])
    assert paths[1].isdisjoint(paths[2])


def records(pdf, rmd, p):
    data = proposal(pdf)
    rules = inspect_pdf(data)
    used = source(rmd)
    assert rules == {k: row[-1] for k, row in used.items()}
    legend = {}
    sizes = []
    two = []
    for k, (_, blocks) in sorted(data.items()):
        fig = k[0]
        ids = frozenset((row[0], hit[3]) for row, hits in blocks.items() for hit in hits)
        assert len(ids) == 2 and legend.setdefault(fig, ids) == ids
        sizes.append(len(blocks))
        both = [r for r in blocks.values() if {h[1] for h in r} == {"<", ">"}]
        assert all({h[0]: h[1] for h in r} == rules[k] for r in both)
        two.append(len(both))
    assert len(set().union(*legend.values())) == 6
    counts = Counter(k[0] for k in data)
    assert sorted(counts.values()) == [2, 2, 4]
    assert sizes == [18, 18, 16, 16, 2, 2, 2, 2] and two == [11, 18, 11, 13, 2, 2, 1, 2]
    assert (sum(sizes[:3]), sum(sizes[-4:])) == (52, 8)
    assert (sum(two[:3]), sum(two[-4:])) == (40, 7)
    print("各图共享的图例页与色块", legend)
    rows, keys = sum(sizes), len(legend)

    def prob(m, q, fixed):
        return (1 if fixed else q) * (1-(1-q)**m)

    def quantities(q, fixed):
        u = sum(1-prob(m, q, fixed) for m in two)
        d = sum(prob(m, q, fixed)-prob(m, q*q, fixed) for m in two)
        b = q if fixed else q*q
        naive = (len(two)-u)*(1-b)/b
        assert b*u <= d and d/b < naive
        return u, d, d/b, naive

    def read_probability(cost):
        return p-keys*cost*(1-p)/rows

    q = read_probability(1)
    assert q == F(301, 380) and keys+q*rows == (keys+rows)*p
    a = quantities(p, False)
    b = quantities(q, True)
    assert a[0] > b[0]
    for case, vals in [("分散", a), ("先读共用项", b)]:
        print(case, "预期漏项、二次损失、抽薄界、只按发现数的界", *(round(float(x), 7) for x in vals))
    for cost in (F(5497, 100), F(5498, 100)):
        prob_row = read_probability(cost)
        value = sum((1-prob_row)**m for m in two)
        assert (value < a[0]) == (cost == F(5497, 100))
        print("一份图例相对一行的成本", float(cost), "先查图例预期遗漏", float(value))

    # 检查全部八条都漏在第一次提议之外时，单次抽查一条也没揭发的概率。
    per_figure = [sum(m for key, m in zip(sorted(data), two, strict=True) if key[0] == i)
                  for i in sorted(counts)]
    assert per_figure == [29, 24, 7]
    empty = prod(1-p+p*(1-p)**m for m in per_figure)
    empty_fixed = (1-q)**sum(two)
    assert empty <= (1-p*p)**(len(two)//max(counts.values()))
    assert empty_fixed <= (1-q)**len(two)
    print("八项都在待查时，揭发零项的概率", float(empty), float(empty_fixed))


if __name__ == "__main__":
    if len(argv) != 3 or not __debug__:
        raise SystemExit(__doc__)
    keep = F(4, 5)
    nested(keep)
    records(Path(argv[1]), Path(argv[2]), keep)
    print("OK")
