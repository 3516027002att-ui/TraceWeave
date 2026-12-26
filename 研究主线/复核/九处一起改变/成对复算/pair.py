import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import json
import itertools
from math import gcd, comb
from fractions import Fraction

import sympy as sp


class MemoryStop(Exception):
    pass


def available_phys_mib():
    if os.name == "nt":
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / (1024.0 * 1024.0)
    return None


def check_mem():
    av = available_phys_mib()
    if av is not None and av < 1700.0:
        raise MemoryStop("available physical memory below 1700 MiB")


def exact_rref(A):
    """Exact rational Gauss-Jordan RREF. Returns (nonzero_rref_rows, pivot_cols, original_row_labels)."""
    m = len(A)
    if m == 0:
        return [], [], []
    n = len(A[0])
    M = [[Fraction(x) for x in row] for row in A]
    labels = list(range(m))
    piv_cols = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if M[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            M[r], M[piv] = M[piv], M[r]
            labels[r], labels[piv] = labels[piv], labels[r]
        pv = M[r][c]
        if pv != 1:
            rowr = M[r]
            M[r] = [x / pv for x in rowr]
        rowr = M[r]
        for i in range(m):
            if i == r:
                continue
            f = M[i][c]
            if f != 0:
                rowi = M[i]
                M[i] = [rowi[j] - f * rowr[j] for j in range(n)]
        piv_cols.append(c)
        r += 1
        if r == m:
            break
    return M[:r], piv_cols, labels[:r]


def nullspace_from_rref(Rrows, piv_cols, ncols):
    pivset = set(piv_cols)
    free = [c for c in range(ncols) if c not in pivset]
    basis = []
    for f in free:
        v = [Fraction(0)] * ncols
        v[f] = Fraction(1)
        for i, p in enumerate(piv_cols):
            v[p] = -Rrows[i][f]
        basis.append(v)
    return basis


def primitive_int_vector(v):
    den = 1
    for x in v:
        if isinstance(x, Fraction):
            d = x.denominator
        else:
            d = 1
        den = den // gcd(den, d) * d
    ints = []
    for x in v:
        if isinstance(x, Fraction):
            ints.append(x.numerator * (den // x.denominator))
        else:
            ints.append(int(x) * den)
    g = 0
    for a in ints:
        g = gcd(g, abs(a))
    if g > 1:
        ints = [a // g for a in ints]
    for a in ints:
        if a != 0:
            if a < 0:
                ints = [-b for b in ints]
            break
    return ints


def exact_rank(A):
    if not A:
        return 0
    _, piv, _ = exact_rref(A)
    return len(piv)


def det_int_small(M):
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if n == 3:
        a, b, c = M[0]
        d, e, f = M[1]
        g, h, i = M[2]
        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if n == 4:
        total = 0
        for j in range(4):
            minor = [[M[r][c] for c in range(4) if c != j] for r in range(1, 4)]
            term = M[0][j] * det_int_small(minor)
            if j % 2 == 0:
                total += term
            else:
                total -= term
        return total
    raise ValueError("det_int_small only for size <= 4")


def fm_strict_positive_feasible(ineqs, d):
    """
    Exact Fourier-Motzkin feasibility for:
        each (coeff, rhs) means coeff dot x >= rhs, x in R^d.
    """
    cur = [([Fraction(c) for c in coeff], Fraction(rhs)) for coeff, rhs in ineqs]
    for _ in range(d):
        pos = []
        neg = []
        zero = []
        for coeff, rhs in cur:
            a = coeff[0]
            rest = coeff[1:]
            if a > 0:
                pos.append((a, rest, rhs))
            elif a < 0:
                neg.append((a, rest, rhs))
            else:
                zero.append((rest, rhs))
        new = list(zero)
        for a, restp, rp in pos:
            for b, restn, rn in neg:
                w1 = -b
                w2 = a
                nc = [w1 * restp[j] + w2 * restn[j] for j in range(len(restp))]
                nr = w1 * rp + w2 * rn
                new.append((nc, nr))
        cur = new
    for coeff, rhs in cur:
        if any(c != 0 for c in coeff):
            raise AssertionError("Fourier-Motzkin elimination did not finish")
        if rhs > 0:
            return False
    return True


def has_strict_positive_null_vector(basis_int, k):
    """basis_int: list of integer vectors spanning the nullspace (length k each)."""
    d = len(basis_int)
    if d == 0:
        return False
    if d == 1:
        v = basis_int[0]
        return all(x > 0 for x in v) or all(x < 0 for x in v)
    ineqs = []
    for j in range(k):
        coeff = [Fraction(basis_int[l][j]) for l in range(d)]
        ineqs.append((coeff, Fraction(1)))
    return fm_strict_positive_feasible(ineqs, d)


def arrangement_lines(group):
    lines = set()
    for t in range(4):
        for gv in range(3):
            pts = []
            for i in range(9):
                x, y = divmod(group[i], 3)
                feats = [x, y, (x + y) % 3, (x - y) % 3]
                if feats[t] == gv:
                    pts.append(i)
            if len(pts) != 3:
                raise AssertionError("line does not have 3 points")
            lines.add(tuple(sorted(pts)))
    return sorted(lines)


def build_pair_matrix(triples, pairs):
    M = []
    for tri in triples:
        z = [1 if i in tri else -1 for i in range(9)]
        M.append([z[i] * z[j] for i, j in pairs])
    return M


def matrix_entity(M, row_triples, pairs_for_entity=None):
    R = len(M)
    C = len(M[0]) if R else 0
    Rref, piv_cols, labels = exact_rref(M)
    rank = len(piv_cols)
    piv_rows = sorted(labels[:rank])
    pivot_sub = [[M[r][c] for c in piv_cols] for r in piv_rows]
    det_nonzero = 1 if sp.Matrix(pivot_sub).det() != 0 else 0
    basis_frac = nullspace_from_rref(Rref, piv_cols, C)
    basis_int = [primitive_int_vector(v) for v in basis_frac]

    kernel_zero = 1
    for v in basis_int:
        for row in M:
            if sum(a * b for a, b in zip(row, v)) != 0:
                kernel_zero = 0
                break
        if kernel_zero == 0:
            break
    basis_indep = 1 if exact_rank(basis_int) == len(basis_int) else 0
    dim_ok = 1 if rank + len(basis_int) == C else 0
    piv_ok = 1 if (len(piv_cols) == rank and len(piv_rows) == rank) else 0

    ent = {
        "row_triples": [list(t) for t in row_triples],
        "rank": rank,
        "pivot_rows": piv_rows,
        "pivot_cols": piv_cols,
        "nullspace_basis": basis_int,
        "checks": {
            "kernel_vectors_annihilate_matrix": kernel_zero,
            "nullspace_basis_linearly_independent": basis_indep,
            "rank_plus_nullity_equals_columns": dim_ok,
            "pivot_submatrix_det_nonzero": det_nonzero,
            "rank_equals_pivot_counts": piv_ok,
        },
    }
    if pairs_for_entity is not None:
        ent["column_pairs"] = [list(p) for p in pairs_for_entity]
    return ent


def analyze_union_subsets(U, pairs):
    R = len(U)
    C = len(U[0])
    cols = [[U[r][c] for r in range(R)] for c in range(C)]
    G = [[0] * C for _ in range(C)]
    for i in range(C):
        for j in range(i, C):
            s = 0
            for r in range(R):
                s += cols[i][r] * cols[j][r]
            G[i][j] = s
            G[j][i] = s

    by_count = {}
    smallest = -1
    certificates = []

    for k in range(1, 5):
        total = comb(C, k)
        def_count = 0
        pos_count = 0
        store_here = (smallest == -1)
        local_certs = []
        cnt_iter = 0

        for S in itertools.combinations(range(C), k):
            cnt_iter += 1
            if (cnt_iter & 1023) == 0:
                check_mem()
            subG = [[G[S[a]][S[b]] for b in range(k)] for a in range(k)]
            detG = det_int_small(subG)
            if detG > 0:
                continue
            if detG < 0:
                raise AssertionError("Gram determinant negative")

            A = [[U[r][c] for c in S] for r in range(R)]
            Rref, piv, _ = exact_rref(A)
            rnk = len(piv)
            if rnk >= k:
                raise AssertionError("Gram det zero but exact rank full")
            def_count += 1

            basis_frac = nullspace_from_rref(Rref, piv, k)
            basis_int = [primitive_int_vector(v) for v in basis_frac]
            # exact identity check for this deficient submatrix
            for v in basis_int:
                for row in A:
                    if sum(a * b for a, b in zip(row, v)) != 0:
                        raise AssertionError("certificate fails A v = 0")
            pos = 1 if has_strict_positive_null_vector(basis_int, k) else 0
            pos_count += pos

            if store_here:
                local_certs.append({
                    "support": list(S),
                    "support_pairs": [list(pairs[c]) for c in S],
                    "primitive_nullspace_basis": basis_int,
                    "strict_positive_null_exists": pos,
                })

        by_count[str(k)] = {
            "subsets_total": total,
            "rank_deficient_count": def_count,
            "strict_positive_null_count": pos_count,
        }
        if store_here and def_count > 0:
            smallest = k
            certificates = local_certs

    if smallest == -1:
        larger_status = "none_of_1_to_4_rank_deficient; stopped and no subsets above 4 checked"
    elif smallest < 4:
        larger_status = "for every k=1..4 all deficient subsets were exactly rank-checked and strict-positive null-vector existence was exactly decided; smallest-k certificates retained"
    else:
        larger_status = "all k=4 deficient subsets retained with primitive integer nullspace basis"

    return {
        "matrix_rows": R,
        "matrix_columns": C,
        "method": "integer Gram determinant nonzero proves full column rank; every det=0 subset is verified by exact rational RREF; strict positive null-vector existence is decided by exact Fourier-Motzkin feasibility",
        "by_column_count": by_count,
        "smallest_rank_deficient_column_count": smallest,
        "certificates_for_smallest_column_count": certificates,
        "larger_dimension_status": larger_status,
        "subsets_above_4_checked": 0,
    }


def build_ternary_rows(union_triples):
    rows = []
    kinds = []
    # old 19: all zero, then single +1 at each position, then single -1 at each position
    rows.append([0] * 9)
    kinds.append(0)
    for i in range(9):
        z = [0] * 9
        z[i] = 1
        rows.append(z)
        kinds.append(1)
    for i in range(9):
        z = [0] * 9
        z[i] = -1
        rows.append(z)
        kinds.append(2)
    # three positive, six negative
    for tri in union_triples:
        z = [-1] * 9
        for i in tri:
            z[i] = 1
        rows.append(z)
        kinds.append(3)
    # three negative, six positive
    for tri in union_triples:
        z = [1] * 9
        for i in tri:
            z[i] = -1
        rows.append(z)
        kinds.append(4)
    return rows, kinds


def make_ternary_matrices(rows, pairs, triples):
    M_jia = []
    M_yi = []
    M_bing = []
    for z in rows:
        jia = [1]
        jia += list(z)
        jia += [zi * zi for zi in z]
        jia += [z[i] * z[j] for i, j in pairs]

        yi = list(jia)
        yi += [z[i] * (z[j] * z[j]) for i in range(9) for j in range(9) if i != j]
        yi += [(z[i] * z[i]) * (z[j] * z[j]) for i, j in pairs]

        bing = list(yi)
        bing += [z[i] * z[j] * z[k] for i, j, k in triples]

        M_jia.append(jia)
        M_yi.append(yi)
        M_bing.append(bing)
    return M_jia, M_yi, M_bing


def ternary_column_labels(pairs, triples):
    jia = ["1"]
    jia += [f"z{i}" for i in range(9)]
    jia += [f"z{i}^2" for i in range(9)]
    jia += [f"z{i}*z{j}" for i, j in pairs]

    yi = list(jia)
    yi += [f"z{i}*z{j}^2" for i in range(9) for j in range(9) if i != j]
    yi += [f"z{i}^2*z{j}^2" for i, j in pairs]

    bing = list(yi)
    bing += [f"z{i}*z{j}*z{k}" for i, j, k in triples]
    return jia, yi, bing


def analyze_ternary_matrix(M):
    R = len(M)
    C = len(M[0])
    Rref, piv_cols, labels = exact_rref(M)
    rank = len(piv_cols)
    piv_rows = sorted(labels[:rank])
    pivot_sub = [[M[r][c] for c in piv_cols] for r in piv_rows]
    det_nonzero = 1 if sp.Matrix(pivot_sub).det() != 0 else 0

    MT = [[M[r][c] for r in range(R)] for c in range(C)]
    RrefT, piv_cols_T, _ = exact_rref(MT)
    rankT = len(piv_cols_T)
    if rankT != rank:
        raise AssertionError("rank(M) != rank(M^T)")

    dep_frac = nullspace_from_rref(RrefT, piv_cols_T, R)
    dep_int = [primitive_int_vector(v) for v in dep_frac]

    dep_zero = 1
    for y in dep_int:
        for c in range(C):
            s = 0
            for r in range(R):
                s += M[r][c] * y[r]
            if s != 0:
                dep_zero = 0
                break
        if dep_zero == 0:
            break
    dep_indep = 1 if exact_rank(dep_int) == len(dep_int) else 0
    dim_ok = 1 if rank + len(dep_int) == R else 0
    piv_ok = 1 if (len(piv_cols) == rank and len(piv_rows) == rank) else 0

    return {
        "rank": rank,
        "pivot_rows": piv_rows,
        "pivot_cols": piv_cols,
        "row_dependency_basis": dep_int,
        "checks": {
            "transpose_nullspace_annihilates_matrix": dep_zero,
            "row_dependency_basis_linearly_independent": dep_indep,
            "rank_plus_dependency_dimension_equals_rows": dim_ok,
            "pivot_submatrix_det_nonzero": det_nonzero,
            "transpose_rank_equals_rank": 1 if rankT == rank else 0,
            "rank_equals_pivot_counts": piv_ok,
        },
    }


def main():
    check_mem()

    groups = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [4, 0, 6, 1, 8, 3, 7, 5, 2],
    ]
    arr1 = arrangement_lines(groups[0])
    arr2 = arrangement_lines(groups[1])
    if len(arr1) != 12 or len(arr2) != 12:
        raise AssertionError("arrangement line count is not 12")
    union = sorted(set(arr1) | set(arr2))
    all_triples = list(itertools.combinations(range(9), 3))
    if len(union) != 18 or len(all_triples) != 84:
        raise AssertionError("unexpected union/all-triple count")

    pairs = list(itertools.combinations(range(9), 2))
    if len(pairs) != 36:
        raise AssertionError("unexpected pair column count")

    M_first = build_pair_matrix(arr1, pairs)
    M_union = build_pair_matrix(union, pairs)
    M_all = build_pair_matrix(all_triples, pairs)

    check_mem()
    ent_first = matrix_entity(M_first, arr1, pairs)
    check_mem()
    ent_union = matrix_entity(M_union, union, pairs)
    check_mem()
    ent_all = matrix_entity(M_all, all_triples, pairs)

    check_mem()
    union_subset_analysis = analyze_union_subsets(M_union, pairs)

    check_mem()
    rows_ternary, row_kinds = build_ternary_rows(union)
    if len(rows_ternary) != 55:
        raise AssertionError("unexpected ternary row count")
    M_jia, M_yi, M_bing = make_ternary_matrices(rows_ternary, pairs, all_triples)
    if len(M_jia[0]) != 55 or len(M_yi[0]) != 163 or len(M_bing[0]) != 247:
        raise AssertionError("unexpected ternary column counts")

    check_mem()
    ent_jia = analyze_ternary_matrix(M_jia)
    check_mem()
    ent_yi = analyze_ternary_matrix(M_yi)
    check_mem()
    ent_bing = analyze_ternary_matrix(M_bing)

    jia_labels, yi_labels, bing_labels = ternary_column_labels(pairs, all_triples)

    field_explanation = (
        "字段解释：所有行列下标均从0开始。第一部分按两组格号产生排布：文序i的坐标由divmod(格号[i],3)得到，选中位置为文序i；每排布4方向×3取值共12行。"
        "row_triples为按三元组字典序升序排列的选中位置行清单；column_pairs为列顺序，即i<j按字典序的C(9,2)对，列值z_i*z_j。"
        "rank为有理数精确秩；pivot_cols为从左到右扫描所得主元列下标；pivot_rows为升序排列的原始行下标基，取这些行与pivot_cols列构成的子矩阵非奇异；"
        "nullspace_basis为矩阵右零空间的整数基，按RREF自由列升序排列，每个向量逐项清分母、约去公因数、首非零分量取正；checks中1表示通过、0表示未通过。"
        "union_subset_analysis对两排布去重并集矩阵的1..4列全部子集逐个判秩：by_column_count的键为列数k，subsets_total=C(36,k)，rank_deficient_count为秩<k的子集数，"
        "strict_positive_null_count为秩不足子集中存在所有分量严格为正的零向量的子集数；整数Gram行列式非零直接证明列满秩，所有Gram行列式为零的子集再用有理数精确RREF核秩；正零向量存在性用精确Fourier-Motzkin判定。"
        "smallest_rank_deficient_column_count为最小秩不足列数（若1..4均无则记为-1）；certificates_for_smallest_column_count保留该最小列数的全部秩不足子集，每项含support（列下标）、support_pairs（对应点对）、"
        "primitive_nullspace_basis（本原整数零空间基）与strict_positive_null_exists（1/0）。larger_dimension_status说明较大列数计数核验情况；subsets_above_4_checked=0表示不检查>4列子集。"
        "第三部分ternary_matrices的row_order_z给出55行次序（每行9个整数）：先全0行，再i=0..8单点+1其余0共9行，再i=0..8单点-1其余0共9行，再两排布并集18个三元组对应的三正六负版本，"
        "再同序18个三元组对应的三负六正版本；row_order_kinds为对应类型码0..4。甲列依次为常数1、全部z_i、全部z_i^2、全部z_i*z_j(i<j)；"
        "乙在甲后依次增加全部z_i*z_j^2(i!=j，按i外层、j内层升序)和全部z_i^2*z_j^2(i<j)；丙在乙后增加全部z_i*z_j*z_k(i<j<k，按字典序)。"
        "column_labels给出每列标签，列数分别为55、163、247。rank、pivot_rows、pivot_cols定义同上；row_dependency_basis为转置零空间基，即行空间依赖关系的本原整数基，向量长度为行数。"
        "第三部分checks中1表示通过、0表示未通过。结果中数值型元素均为整数。"
    )

    result = {
        "field_explanation": field_explanation,
        "part1_pair_models": {
            "arrangement_1_lines": [list(t) for t in arr1],
            "arrangement_2_lines": [list(t) for t in arr2],
            "union_lines": [list(t) for t in union],
            "all_triples_count": 84,
            "pair_columns": [list(p) for p in pairs],
            "matrices": {
                "first_arrangement": ent_first,
                "union": ent_union,
                "all_combinations": ent_all,
            },
        },
        "union_subset_analysis": union_subset_analysis,
        "ternary_matrices": {
            "row_order_z": [list(z) for z in rows_ternary],
            "row_order_kinds": row_kinds,
            "row_order_explanation": "rows 0: zero; 1..9: single +1 at i=0..8; 10..18: single -1 at i=0..8; 19..36: three-positive-six-negative for sorted union triples; 37..54: three-negative-six-positive for the same sorted union triples",
            "column_labels": {
                "jia": jia_labels,
                "yi": yi_labels,
                "bing": bing_labels,
            },
            "matrices": {
                "jia": ent_jia,
                "yi": ent_yi,
                "bing": ent_bing,
            },
        },
    }

    check_mem()
    with open("result.json", "x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))

    return {
        "first_rank": ent_first["rank"],
        "union_rank": ent_union["rank"],
        "all_rank": ent_all["rank"],
        "union_subset_counts": union_subset_analysis["by_column_count"],
        "smallest_deficient_k": union_subset_analysis["smallest_rank_deficient_column_count"],
        "jia_rank": ent_jia["rank"],
        "yi_rank": ent_yi["rank"],
        "bing_rank": ent_bing["rank"],
    }


if __name__ == "__main__":
    try:
        summary = main()
        print(json.dumps(summary, ensure_ascii=False))
    except MemoryStop as exc:
        # Stop immediately on low available physical memory; write a small UTF-8 notice exclusively.
        notice = {
            "field_explanation": "available physical memory fell below 1700 MiB; computation stopped",
            "stopped_due_to_low_memory": 1,
        }
        try:
            with open("result.json", "x", encoding="utf-8") as f:
                json.dump(notice, f, ensure_ascii=False, separators=(",", ":"))
        finally:
            raise
