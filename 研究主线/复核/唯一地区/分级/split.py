#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import time
import json
import warnings

_TO_FREEZE = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
for _name in _TO_FREEZE:
    os.environ[_name] = "1"
os.environ.setdefault("HIGHS_THREADS", "1")

import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

warnings.filterwarnings("ignore", message="Unrecognized options detected.*")

DATA_FILE = "rows.json"
OUT_FILE = "split.json"
ZERO_CLASSES = ("0", "grey", "striped")
ONE_CLASSES = ("1", "+", "-")
PAIR_COLUMNS = ((0, 1), (0, 2), (1, 2))
MILP_OPTIONS = {
    "disp": False,
    "presolve": True,
    "mip_rel_gap": 0.0,
    "mip_abs_gap": 0.0,
    "threads": 1,
}


def load_columns(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or len(data) != 45:
        raise ValueError("rows.json must contain 45 regions")
    rows = list(data.values())
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("each region must have three cells")
        for cell in row:
            if not isinstance(cell, list) or len(cell) < 1:
                raise ValueError("each cell must be [category, mark]")
            if cell[0] not in ("+", "-", "grey", "striped"):
                raise ValueError("unknown original category: %r" % (cell[0],))
    return [[row[j][0] for row in rows] for j in range(3)]


def recode_column(values, bits):
    # bits[0] controls class 0 (grey/striped), bits[1] controls class 1 (+/-).
    b0, b1 = bits[0], bits[1]
    out = []
    for v in values:
        if v in ("grey", "striped"):
            out.append("0" if b0 == "0" else v)
        elif v in ("+", "-"):
            out.append("1" if b1 == "0" else v)
        else:
            raise ValueError("unexpected category: %r" % (v,))
    return out


def is_zero_class(v):
    if v in ZERO_CLASSES:
        return True
    if v in ONE_CLASSES:
        return False
    raise ValueError("unexpected recoded value: %r" % (v,))


def witness_from_counts(counts, triples):
    w = []
    for t, cnt in zip(triples, counts):
        c = int(cnt)
        if c > 0:
            w.append([t[0], t[1], t[2], c])
    return w


def verify_witness(witness, transformed, levels, p, triples, obj_int,
                   expected_obj):
    if not isinstance(witness, list):
        raise ValueError("witness is not a list")
    n = len(triples)
    triple_index = {t: i for i, t in enumerate(triples)}
    level_index = [{v: i for i, v in enumerate(levels[j])} for j in range(3)]
    counts = np.zeros(n, dtype=np.int64)
    seen = set()

    m1 = [np.zeros(len(levels[j]), dtype=np.int64) for j in range(3)]
    m2 = {}
    for k, (i, j) in enumerate(PAIR_COLUMNS):
        if p[k] == "1":
            m2[k] = np.zeros((len(levels[i]), len(levels[j])),
                             dtype=np.int64)

    for entry in witness:
        if not isinstance(entry, list) or len(entry) != 4:
            raise ValueError("witness entry must have four fields")
        a, b, c, freq = entry
        if (not isinstance(freq, int)) or isinstance(freq, bool) or freq <= 0:
            raise ValueError("witness frequency is not a positive integer")
        t = (a, b, c)
        if t in seen:
            raise ValueError("duplicate triple in witness")
        if a not in level_index[0] or b not in level_index[1] or c not in level_index[2]:
            raise ValueError("witness value outside level support")
        if t not in triple_index:
            raise ValueError("witness triple outside Cartesian model")
        seen.add(t)
        idx = triple_index[t]
        counts[idx] = freq
        values = (a, b, c)
        for j in range(3):
            m1[j][level_index[j][values[j]]] += freq
        for k, (i, j) in enumerate(PAIR_COLUMNS):
            if p[k] == "1":
                m2[k][level_index[i][values[i]], level_index[j][values[j]]] += freq

    # All one-dimensional margins, including levels whose expected count is >0.
    for j in range(3):
        expected = np.zeros(len(levels[j]), dtype=np.int64)
        for v in transformed[j]:
            expected[level_index[j][v]] += 1
        if not np.array_equal(m1[j], expected):
            raise ValueError("one-dimensional margin check failed for column %d" % j)

    # All specified two-dimensional joint distributions, including zero cells.
    for k, (i, j) in enumerate(PAIR_COLUMNS):
        if p[k] == "1":
            expected = np.zeros((len(levels[i]), len(levels[j])),
                                dtype=np.int64)
            for x, y in zip(transformed[i], transformed[j]):
                expected[level_index[i][x], level_index[j][y]] += 1
            if not np.array_equal(m2[k], expected):
                raise ValueError("two-dimensional margin check failed for pair %d" % k)

    got_obj = int(obj_int @ counts)
    if got_obj != int(expected_obj):
        raise ValueError("objective check failed: %d != %d" %
                         (got_obj, int(expected_obj)))
    return counts, got_obj


def solve_direction(sign, obj_float, integrality, bounds, constraint,
                    A_int, b_int, obj_int, triples):
    res = milp(
        sign * obj_float,
        integrality=integrality,
        bounds=bounds,
        constraints=constraint,
        options=MILP_OPTIONS,
    )
    if res is None:
        raise RuntimeError("optimizer returned no result")
    if (not bool(getattr(res, "success", False))) or res.status != 0:
        raise RuntimeError("optimizer unsuccessful: status=%r message=%r" %
                           (getattr(res, "status", None),
                            getattr(res, "message", None)))
    if res.x is None:
        raise RuntimeError("optimizer returned no primal vector")
    x_float = np.asarray(res.x, dtype=float)
    x_int = np.rint(x_float).astype(np.int64)
    if x_int.size != len(triples):
        raise RuntimeError("solution vector has wrong length")
    if np.max(np.abs(x_float - x_int)) > 1e-5:
        raise RuntimeError("solution is not integral")
    if np.any(x_int < 0):
        raise RuntimeError("solution has negative entry")
    if not np.array_equal(A_int @ x_int, b_int):
        raise RuntimeError("solution violates model constraints")
    obj_val = int(obj_int @ x_int)
    expected_solver_obj = sign * obj_val
    if res.fun is None or abs(float(res.fun) - expected_solver_obj) > 1e-6:
        raise RuntimeError("solver objective disagrees with integer witness")
    dual = getattr(res, "mip_dual_bound", None)
    if dual is not None and abs(float(dual) - expected_solver_obj) > 1e-6:
        raise RuntimeError("solver dual bound is not integer-tight")
    gap = getattr(res, "mip_gap", None)
    if gap is not None and float(gap) > 1e-7:
        raise RuntimeError("solver MIP gap is not zero")
    witness = witness_from_counts(x_int, triples)
    return obj_val, witness


def main():
    t_start = time.perf_counter()
    columns = load_columns(DATA_FILE)
    total = len(columns[0])
    results = []
    failures = []
    success_count = 0
    all_verified = True

    for s_code in range(64):
        s = format(s_code, "06b")
        bits = [s[0:2], s[2:4], s[4:6]]
        transformed = [recode_column(columns[j], bits[j]) for j in range(3)]
        levels = [sorted(set(transformed[j])) for j in range(3)]
        triples = [(a, b, c) for a in levels[0]
                   for b in levels[1] for c in levels[2]]
        n = len(triples)
        obj_int = np.array(
            [1 if all(is_zero_class(t[j]) for j in range(3)) else 0
             for t in triples],
            dtype=np.int64,
        )
        obj_float = obj_int.astype(float)
        integrality = np.ones(n, dtype=int)
        bounds = Bounds(np.zeros(n, dtype=float),
                        np.full(n, float(total), dtype=float))

        base_rows = []
        base_rhs = []
        for j in range(3):
            for v in levels[j]:
                base_rows.append([1 if t[j] == v else 0 for t in triples])
                base_rhs.append(sum(1 for x in transformed[j] if x == v))

        for p_code in range(8):
            p = format(p_code, "03b")
            try:
                rows = list(base_rows)
                rhs = list(base_rhs)
                for k, (i, j) in enumerate(PAIR_COLUMNS):
                    if p[k] == "1":
                        for u in levels[i]:
                            for v in levels[j]:
                                rows.append(
                                    [1 if (t[i] == u and t[j] == v) else 0
                                     for t in triples]
                                )
                                rhs.append(sum(
                                    1 for x, y in zip(transformed[i], transformed[j])
                                    if x == u and y == v
                                ))
                A_int = np.asarray(rows, dtype=np.int64)
                b_int = np.asarray(rhs, dtype=np.int64)
                constraint = LinearConstraint(A_int.astype(float),
                                             b_int.astype(float),
                                             b_int.astype(float))

                low_val, low_witness = solve_direction(
                    1, obj_float, integrality, bounds, constraint,
                    A_int, b_int, obj_int, triples
                )
                high_val, high_witness = solve_direction(
                    -1, obj_float, integrality, bounds, constraint,
                    A_int, b_int, obj_int, triples
                )

                low_counts, low_checked = verify_witness(
                    low_witness, transformed, levels, p, triples,
                    obj_int, low_val
                )
                high_counts, high_checked = verify_witness(
                    high_witness, transformed, levels, p, triples,
                    obj_int, high_val
                )
                if low_checked != low_val or high_checked != high_val:
                    raise RuntimeError("integer witness objective mismatch")
                if low_val > high_val:
                    raise RuntimeError("lower bound exceeds upper bound")
                if np.max(np.abs(low_counts - np.rint(low_counts))) != 0:
                    raise RuntimeError("lower witness is not integral")
                if np.max(np.abs(high_counts - np.rint(high_counts))) != 0:
                    raise RuntimeError("upper witness is not integral")

                results.append({
                    "s": s,
                    "p": p,
                    "low": int(low_val),
                    "high": int(high_val),
                    "lo": low_witness,
                    "hi": high_witness,
                })
                success_count += 1
            except Exception as exc:
                all_verified = False
                msg = "%s: %s" % (type(exc).__name__, exc)
                failures.append({"s": s, "p": p, "error": msg})
                results.append({"s": s, "p": p, "error": msg})

    with open(OUT_FILE, "x", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, allow_nan=False,
                  separators=(",", ":"))
        f.write("\n")

    elapsed = time.perf_counter() - t_start
    print("elapsed_seconds=%.6f" % elapsed)
    print("successful_groups=%d" % success_count)
    print("failed_rows=%d" % len(failures))
    for failure in failures:
        print("FAIL %s %s %s" % (failure["s"], failure["p"], failure["error"]))
    print("specified_constraints_passed=%s" %
          ("true" if (all_verified and success_count == 512 and not failures)
           else "false"))


if __name__ == "__main__":
    main()
