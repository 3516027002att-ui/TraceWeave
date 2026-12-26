"""复核 DeepSeek 的逐行输出。用外部公式验回答，用生成树和跨组反例验分量。
python -B -X utf8 check_fine_replica.py
"""

import json
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product

from check_evidence_refinement import minimal
from check_fine_future import DIGEST, REPLICA, key

ROOT = REPLICA / "版本复算"
FILES = {
    "task.txt": "2b15095a96a520080784cddff411788d4247cc64b6c27976f94b3c3c4bfd874b",
    "data.json": "c7e26c7e4abde008889243910e0b2f97c303558eaa9202dddc8c77d9798c1b98",
    "run.json": "004db40c71e501973fe54eac4e14e109bbe26cf11c16816ed1cf412510514e53",
    "verify.py": "3b0607cbd7252ab3a1a53176124b8bd3d65d8c4169457685af6c95068d045a80",
    "result.json": "66487fe304390bcb331aea0843fb4cf426a3d4de0c4b34f2c35ced0c3b9dba5b",
}


def certify(rows, labels, ids):
    """每分量给出足够连通的边，分量之间每一对同答版本找异答反例。"""
    groups, by_label, ix = defaultdict(set), defaultdict(set), defaultdict(set)
    universe = set(range(len(rows)))
    for i, (x, y, g) in enumerate(zip(rows, labels, ids, strict=True)):
        groups[g].add(i)
        by_label[y].add(i)
        for pos, value in enumerate(x):
            ix[pos, value].add(i)
    bad = {y: universe - good for y, good in by_label.items()}

    def witness(i, j):
        assert labels[i] == labels[j]
        fixed = [p for p, v in enumerate(rows[i]) if rows[j][p] == v]
        pool = bad[labels[i]]
        for p in fixed:
            pool = pool.intersection(ix[p, rows[i][p]])
            if not pool:
                return None
        k = next(iter(pool))
        assert labels[k] != labels[i] and all(rows[k][p] == rows[i][p] for p in fixed)
        return k

    n_edge = n_block = 0
    for first, block in groups.items():
        assert min(block) == first and len({labels[i] for i in block}) == 1
        left = block - {first}
        stack = [first]
        while left and stack:
            i = stack.pop()
            for j in sorted(left):
                if witness(i, j) is None:
                    stack.append(j)
                    left.remove(j)
                    n_edge += 1
        assert not left
    for g, h in combinations(groups, 2):
        if labels[g] != labels[h]:
            continue
        for i, j in product(groups[g], groups[h]):
            assert witness(i, j) is not None
            n_block += 1
    assert n_edge == len(rows) - len(groups)
    return len(by_label), len(groups), n_edge, n_block


def check():
    for name, digest in FILES.items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    raw = (REPLICA / "result.json").read_bytes()
    assert sha256(raw).hexdigest() == DIGEST["result.json"]
    tables = [row for row, _, _ in json.loads(raw)]
    assert tables == json.loads((ROOT / "data.json").read_bytes())
    result = json.loads((ROOT / "result.json").read_bytes())
    inputs = {"short": {}, "full": {}, "pair": {}}
    assert result.keys() == inputs.keys()
    tests = [(), *((v,) for v in range(-3, 6)), (11, -7)]
    for raw, h in product(tables, (0, 1)):
        diff = [a - 2 * b for a, b in zip(raw[2::4], raw[::4], strict=True)]
        t, m = sum(diff) - h, max(diff)
        assert t == 7 - h
        bits = "".join(str(int(t + sum(z) >= max((m,) + z))) for z in tests)
        for name, f in [
            ("short", [m]),
            ("full", raw),
            ("pair", raw[::2]),
        ]:
            row = tuple(f) + (h,)
            assert inputs[name].setdefault(row, (bits, t, m)) == (bits, t, m)
    for name, src in inputs.items():
        xs = sorted(src)
        fs = [src[x] for x in xs]
        got = result[name]
        assert [r[0] for r in got] == list(map(list, xs))
        assert [r[1] for r in got] == [t[0] for t in fs]
        assert all(len(r) == 4 and len(r[2]) == 3 for r in got)
        if name != "short":
            assert all(r[3] is None for r in got)
        for k, prefix in enumerate([1, 10, 11]):
            y = [key(t, m, k) for bits, t, m in fs]
            bits = [s[:prefix] for s, t, m in fs]
            assert len(set(y)) == len(set(bits)) == len(set(zip(bits, y, strict=True)))
            stats = certify(xs, y, [r[2][k] for r in got])
            if name == "short":
                groups = minimal(xs, y)
                expected = [sorted(sorted(z) for z in v) for v in groups]
                assert [r[3][k] for r in got] == expected
                assert all(len(r[3]) == 3 for r in got)
            print(name, len(xs), "上限", k, "答类、分量、树边、异答见证对", stats)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    check()
