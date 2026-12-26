import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"

import ctypes

_AVAIL_LIMIT = 2.1 * (1024.0 ** 3)


def _available_physical_memory():
    if os.name != "nt":
        return None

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

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    if not ok:
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullAvailPhys)


def check_memory():
    avail = _available_physical_memory()
    if avail is not None and avail < _AVAIL_LIMIT:
        raise RuntimeError("available physical memory below 2.1 GiB; stopping")


check_memory()

import json
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "hansen_dwi.dta")
OUT_FILE = os.path.join(BASE_DIR, "aggregate.json")


def accumulate(agg, t, y):
    uniq, inv = np.unique(t, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=y)
    for u, c, s in zip(uniq.tolist(), counts.tolist(), sums.tolist()):
        key = float(u)
        cur = agg.get(key)
        if cur is None:
            agg[key] = [int(c), float(s)]
        else:
            cur[0] += int(c)
            cur[1] += float(s)


agg_left = {}
agg_right = {}

reader = pd.read_stata(
    DATA_FILE,
    columns=["Alcohol1", "recidivism"],
    convert_categoricals=False,
    chunksize=250000,
)

for chunk in reader:
    check_memory()
    alcohol = chunk["Alcohol1"].to_numpy(dtype=np.float64, copy=False)
    recid = chunk["recidivism"].to_numpy(dtype=np.float64, copy=False)
    valid = np.isfinite(alcohol) & np.isfinite(recid)
    if not valid.any():
        continue
    alcohol = alcohol[valid]
    recid = recid[valid]
    x = alcohol - 80.0
    is_right = x >= 0.0
    is_left = ~is_right
    if is_right.any():
        accumulate(agg_right, x[is_right], recid[is_right])
    if is_left.any():
        accumulate(agg_left, -x[is_left], recid[is_left])


def make_arrays(agg):
    keys = sorted(agg.keys())
    t = np.asarray(keys, dtype=np.float64)
    n = np.asarray([agg[k][0] for k in keys], dtype=np.float64)
    sy = np.asarray([agg[k][1] for k in keys], dtype=np.float64)
    return t, n, sy


t_left, n_left, sy_left = make_arrays(agg_left)
t_right, n_right, sy_right = make_arrays(agg_right)


def design2(s):
    return np.column_stack((np.ones_like(s), s, s * s))


def design3(s):
    s2 = s * s
    return np.column_stack((np.ones_like(s), s, s2, s2 * s))


def fit_at_h(t, n, sy, h):
    k = int(np.searchsorted(t, h, side="left"))
    if k < 3:
        raise RuntimeError("too few distinct t values for quadratic h fit")
    tt = t[:k]
    nn = n[:k]
    yy = sy[:k]
    w = h - tt
    scale = float(tt[-1])
    if scale <= 0.0:
        scale = float(h)
    s = tt / scale
    P = design2(s)
    A = P.T @ (P * (nn * w)[:, None])
    rhs_y = P.T @ (w * yy)
    e0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    s3 = s * s * s
    bz = P.T @ (nn * w * s3)
    sol = np.linalg.solve(A, np.column_stack((rhs_y, e0, bz)))
    a = float(sol[0, 0])
    q2 = sol[:, 1].copy()
    L = float(sol[0, 2]) * (scale ** 3)
    return a, L, q2, scale


def fit_at_b(t, n, sy, b):
    k = int(np.searchsorted(t, b, side="left"))
    if k < 4:
        raise RuntimeError("too few distinct t values for cubic b fit")
    tt = t[:k]
    nn = n[:k]
    yy = sy[:k]
    w = b - tt
    scale = float(tt[-1])
    if scale <= 0.0:
        scale = float(b)
    s = tt / scale
    P = design3(s)
    A = P.T @ (P * (nn * w)[:, None])
    rhs_y = P.T @ (w * yy)
    e3 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    sol = np.linalg.solve(A, np.column_stack((rhs_y, e3)))
    theta = sol[:, 0]
    q3 = sol[:, 1].copy()
    v = float(theta[3]) / (scale ** 3)
    return v, q3, scale


h_left = 32.25
h_right = 86.75
a_left, L_left, q2_left, scale_h_left = fit_at_h(
    t_left, n_left, sy_left, h_left
)
a_right, L_right, q2_right, scale_h_right = fit_at_h(
    t_right, n_right, sy_right, h_right
)

values_left = []
values_right = []

for b_int in range(5, 401):
    check_memory()
    b = float(b_int)
    v_left, _, _ = fit_at_b(t_left, n_left, sy_left, b)
    v_right, _, _ = fit_at_b(t_right, n_right, sy_right, b)
    values_left.append(float(a_left - L_left * v_left))
    values_right.append(float(a_right - L_right * v_right))

vals_left_arr = np.asarray(values_left, dtype=np.float64)
vals_right_arr = np.asarray(values_right, dtype=np.float64)
if not np.all(np.isfinite(vals_left_arr)) or not np.all(
    np.isfinite(vals_right_arr)
):
    raise FloatingPointError("non-finite corrected intercept")

idx_min = int(np.argmin(vals_left_arr))
idx_max = int(np.argmax(vals_left_arr))
left_min = [5 + idx_min, float(vals_left_arr[idx_min])]
left_max = [5 + idx_max, float(vals_left_arr[idx_max])]


def intercept_weight_at_j(j):
    jf = float(j)
    if h_right <= jf:
        return 0.0
    wh = h_right - jf
    sj = jf / scale_h_right
    p2 = np.array([1.0, sj, sj * sj], dtype=np.float64)
    return float(wh * float(q2_right @ p2))


def u_and_fit_at(j, b, wa):
    if b <= j:
        return float(wa), None, None
    v, q3, scale = fit_at_b(t_right, n_right, sy_right, b)
    sj = j / scale
    sj2 = sj * sj
    p3 = np.array([1.0, sj, sj2, sj2 * sj], dtype=np.float64)
    wv = (b - j) * float(q3 @ p3) / (scale ** 3)
    return float(wa - L_right * wv), v, scale


roots = []

for j in range(70, 87):
    wa = intercept_weight_at_j(j)
    lo0 = 70.0
    hi0 = 72.0 if j <= 71 else 87.0
    u_lo = wa if lo0 <= j else u_and_fit_at(j, lo0, wa)[0]
    u_hi = wa if hi0 <= j else u_and_fit_at(j, hi0, wa)[0]
    if (u_lo > 0.0 and u_hi < 0.0) or (u_lo < 0.0 and u_hi > 0.0):
        lo = lo0
        hi = hi0
        flo = u_lo
        for _ in range(42):
            mid = 0.5 * (lo + hi)
            fmid = wa if mid <= j else u_and_fit_at(j, mid, wa)[0]
            if fmid == 0.0:
                lo = mid
                hi = mid
                flo = 0.0
            elif (flo > 0.0 and fmid < 0.0) or (flo < 0.0 and fmid > 0.0):
                hi = mid
            else:
                lo = mid
                flo = fmid
        b_root = 0.5 * (lo + hi)
        u_root, v_root, _ = u_and_fit_at(j, b_root, wa)
        if v_root is None:
            v_root, _, _ = fit_at_b(t_right, n_right, sy_right, b_root)
        z = float(a_right - L_right * v_root)
        needed_left = float(z + 0.0177)
        roots.append([j, float(b_root), float(u_root), z, needed_left])
    else:
        roots.append([j, None, None, None, None])

result = {
    "left": {
        "a": float(a_left),
        "L": float(L_left),
        "values": values_left,
        "min": left_min,
        "max": left_max,
    },
    "right": {
        "a": float(a_right),
        "L": float(L_right),
        "values": values_right,
    },
    "roots": roots,
}

with open(OUT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        result,
        f,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
