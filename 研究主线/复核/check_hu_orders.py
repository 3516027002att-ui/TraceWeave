"""只用成稿读出的六项概率，用严格序、弱序分别复核所有候选。需要 SciPy、NumPy。
python -B check_hu_orders.py manuscript.pdf
不读取 Rmd。每个变量是某种符号取值方式的概率，单位是万分之一。
"""
from itertools import product, permutations
import os
from pathlib import Path
from sys import argv
import warnings

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from trace_hu import EFFECT, pdf_text


def solve(observations, ties):
    # 严格大小顺序或允许相等的弱序。最后一坐标表示原点所在档。
    if ties:
        orders = [v for v in product(range(5), repeat=5) if set(v) == set(range(1 + max(v)))]
    else:
        orders = list(permutations(range(5)))
    T = np.array(orders).T
    assert len(orders) == (541 if ties else 120)
    z = T[4]
    inputs = [m for m in observations if "between" not in m["label"].lower()]
    targets = [m for m in observations if "between" in m["label"].lower()]
    assert len(inputs) == 4 and len(targets) == 2

    def indicator(m, a, b):
        return a > b if m["op"] == ">" else a < b

    def count(m):
        return int(m["p"].replace(".", ""))

    base = [indicator(m, T[i], z) for i, m in enumerate(inputs)]
    counts = [count(m) for m in inputs]
    choices = list(permutations(range(4), 2))

    def ok(rows, b):
        A = np.array(base + rows + [np.ones(len(z))], dtype=int)
        keep = np.unique(A, axis=1)
        rhs = counts + b + [10000]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads.*",
                                    category=OptimizeWarning)
            res = linprog(np.zeros(keep.shape[1]), A_eq=keep, b_eq=rhs,
                          method="highs", options={"threads": 1})
        assert res.status in (0, 2)
        if res.success:
            assert np.max(np.abs(keep @ res.x - rhs)) < 1e-6 and min(res.x) > -1e-6
        return res.success

    local = [[(i, j) for i, j in choices if ok([indicator(t, T[i], T[j])], [count(t)])]
             for t in targets]
    singles = list(product(*local))
    joint = [z for z in singles if ok([indicator(t, T[i], T[j])
             for t, (i, j) in zip(targets, z, strict=True)], [count(t) for t in targets])]
    print("允许并列" if ties else "严格排序", len(orders), "逐条通过", len(singles), "共同通过", len(joint))
    assert [len(v) for v in local] == [7, 6] and len(joint) == 35
    assert len([z for z in joint if len(set(z[0] + z[1])) == 4]) == 7
    return set(joint)


if __name__ == "__main__":
    if not __debug__ or len(argv) != 2:
        raise SystemExit("请启用断言。用法 check_hu_orders.py manuscript.pdf")
    records = list(EFFECT.finditer(pdf_text(Path(argv[1]))))
    assert solve(records, False) == solve(records, True)
