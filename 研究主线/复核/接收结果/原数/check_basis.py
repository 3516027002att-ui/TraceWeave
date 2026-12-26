"""用少数实际存在的行类型核各模型的比例自由度。纯整数，不拟合、不建7500平方矩阵。"""

from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import json
import csv


def verify(rows):
    points = defaultdict(set)
    for r in rows:
        points[(r[2], r[5], r[8])].add(tuple(r[:2]))
    history = set(product((0, 1), repeat=3))
    assert set(points) == history
    lattice = {(i, j) for i in (1, 2) for j in (0, 1)}
    common = set.intersection(*points.values())
    assert lattice <= common

    # 每个参考行与本组3行相连。独立的三个行坐标为(1,1,0),(1,2,0),(1,1,1)。
    # 在共享斜率时不重复后两项。主效应时历史只能用截距和3个单位位。
    def edges(mode):
        graph = defaultdict(set)
        for g in sorted(history):
            for a, b in sorted(points[g]):
                key = g, a, b
                if mode == "full":
                    coef = {(g, 1, 0): 2 - a - b, (g, 2, 0): a - 1, (g, 1, 1): b}
                else:
                    z = (0, 0, 0)
                    coef = {(z, 2, 0): a - 1, (z, 1, 1): b}
                    if mode == "shared":
                        coef[(g, 1, 0)] = 1
                        coef[(z, 1, 0)] = coef.get((z, 1, 0), 0) - (a - 1) - b
                    else:
                        coef[(z, 1, 0)] = 2 - a - b - sum(g)
                        for j in range(3):
                            bit = tuple(int(i == j) for i in range(3))
                            coef[(bit, 1, 0)] = g[j]

                def row(h, i, t):
                    if mode == "full":
                        return tuple(
                            v * int(h == g1)
                            for g1 in sorted(history)
                            for v in (1, i, t)
                        )
                    if mode == "shared":
                        return tuple(int(h == g1) for g1 in sorted(history)) + (i, t)
                    return (1, *h, i, t)

                expected = row(*key)
                rebuilt = tuple(
                    sum(v * row(*k)[j] for k, v in coef.items())
                    for j in range(len(expected))
                )
                assert expected == rebuilt
                for k, v in coef.items():
                    assert (k[1], k[2]) in points[k[0]]
                    if v:
                        graph[k].add(key)
                        graph[key].add(k)
        return graph

    for mode, n in (("full", 8), ("shared", 1), ("small", 1)):
        graph = edges(mode)
        unseen = set(graph)
        parts = []
        while unseen:
            todo = [min(unseen)]
            component = set()
            while todo:
                v = todo.pop()
                if v not in unseen:
                    continue
                unseen.remove(v)
                component.add(v)
                todo.extend(graph[v])
            parts.append(component)
        assert len(parts) == n
        if n == 8:
            assert all(len({a for a, b, c in part}) == 1 for part in parts)
        print(mode, len(graph), len(parts), [len(v) for v in parts])
    print("共同基线取值对", len(common))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    p = cli.parse_args().data
    assert __debug__
    meta = json.loads(Path(__file__).with_name("读数固定.json").read_bytes())
    assert sha256(p.read_bytes()).hexdigest() == meta["input"]
    with p.open(encoding="utf8", newline="") as f:
        data = csv.reader(f)
        next(data)
        verify([list(map(int, r)) for r in data])
