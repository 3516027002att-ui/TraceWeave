"""在已枚出的同式记录中找合格的另一端。只查表面字串和跨度。
python -B -X utf8 check_role_partners.py 史记原件目录
"""

from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
from check_shiji_roles import (
    read_book,
    clean,
    bridges,
    compare,
    names,
    record_box,
    BOOKS,
)


def exception(pair, older, budget=2):
    """有无至多两个不同禁字串，避开本对，同时击中此前每一对。"""

    def choose(block):
        hit = next((q for q in older if not block & q), None)
        if hit is None:
            return block
        if len(block) == budget:
            return None
        for u in sorted(hit - pair):
            r = choose(block | {u})
            if r is not None:
                return r
        return None

    return choose(frozenset())


def reduce_rows(rows, reverse=False):
    """依右端先后筛选。反向时按左端从晚到早。并列时给固定次序。"""

    def rank(r):
        a, b = record_box(r)
        return (-a if reverse else b, r)

    reps = []
    old = []
    for r in sorted(rows, key=rank):
        s = names(r)
        if exception(s, old) is not None:
            reps.append(r)
            old.append(s)
            assert len(reps) <= 6
    return reps


def first_fit(reps, q, reverse=False):
    a, b = record_box(q)
    for p in reps:
        i, j = record_box(p)
        if i < b if reverse else j > a:
            break
        if names(p).isdisjoint(names(q)):
            return p
    return None


def checks(pool):
    direct = {}
    expected = Counter()
    for key, p, q, ab, xy in compare(pool):
        flip = int(p[-1] != q[-1])
        f = (key, flip, q, False)
        b = (key, flip, p, True)
        direct[f] = min(direct.get(f, (ab[1], p)), (ab[1], p))
        direct[b] = min(direct.get(b, (-xy[0], q)), (-xy[0], q))
        expected[key, flip] += 1
    found = {}
    reps_total = 0
    sizes = Counter()
    naive = by_name = 0
    for key, rows in pool.items():
        naive += len(rows) * (len(rows) - 1) // 2
        by_name += len({(r[-1], names(r)) for r in rows})
        for rev in (False, True):
            small = [reduce_rows([r for r in rows if r[-1] == o], rev) for o in (0, 1)]
            reps_total += sum(map(len, small))
            sizes.update(len(v) for v in small)
            for q in rows:
                for o, rs in enumerate(small):
                    p = first_fit(rs, q, rev)
                    if p is not None:
                        i, j = record_box(p)
                        found[key, int(o != q[-1]), q, rev] = (-i if rev else j, p)
    assert found == direct
    for flip in (0, 1):
        ends = [
            {(k, q) for k, c, q, v in found if c == flip and v == rev}
            for rev in (False, True)
        ]
        print(
            "换向",
            flip,
            "配对数",
            sum(v for (k, c), v in expected.items() if c == flip),
            "所有可任左、右及任一端",
            len(ends[1]),
            len(ends[0]),
            len(ends[0] | ends[1]),
        )
    return (
        sum(map(len, pool.values())),
        naive,
        by_name,
        reps_total,
        dict(sorted(sizes.items())),
    )


def run(folder):
    pairs = list(map(frozenset, combinations("ABCD", 2)))
    assert all(exception(p, pairs[:i]) is not None for i, p in enumerate(pairs))
    assert exception(frozenset("EF"), pairs) is None
    # 原始顺序中同名记录过多。先按名字留一份不能保证留下所有可用的旧记录。
    for no in BOOKS:
        ps, _ = read_book(folder, no)
        t = clean("".join(ps))
        out = checks(bridges(t))
        print(no, "单条见证、逐对次数、按名字去重、双向保留合计、各组条数", out)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run(Path(sys.argv[1]))
