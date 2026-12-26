import os

for _env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_name] = "1"

import ctypes
import hashlib
import json
import sys
import time

import numpy as np

EXPECTED_SHA256 = "b3159dafab1eabc73bf3b9979cb307952ef305db0a3057a81ee416dc3b0e89dc"
N_ROWS = 7500
MAX_ITER = 100
TOL = 1e-10
PATTERNS = ("000", "001", "010", "011", "100", "101", "110", "111")
EXPECTED_HEADER = [
    "X1_0", "X2_0", "A_1", "X1_1", "X2_1",
    "A_2", "X1_2", "X2_2", "A_3", "Y_B",
]


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty(z.shape, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_logit(X, y, w=None, name="fit"):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, k = X.shape
    if w is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(w, dtype=np.float64)
    beta = np.zeros(k, dtype=np.float64)
    iterations = 0
    last_change = np.inf
    converged = False
    for it in range(1, MAX_ITER + 1):
        p = sigmoid(X @ beta)
        grad = X.T @ (w * (y - p))
        W = w * p * (1.0 - p)
        H = X.T @ (X * W[:, None])
        H = 0.5 * (H + H.T)
        try:
            delta = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f"{name}: singular Hessian at iteration {it}: {exc}") from exc
        if not np.all(np.isfinite(delta)):
            raise RuntimeError(f"{name}: non-finite Newton step at iteration {it}")
        beta = beta + delta
        iterations = it
        last_change = float(np.max(np.abs(delta)))
        if last_change < TOL:
            converged = True
            break
    if not converged:
        raise RuntimeError(
            f"{name}: did not converge within {MAX_ITER} iterations; "
            f"last max coefficient change={last_change:.6e}"
        )
    p = sigmoid(X @ beta)
    grad = X.T @ (w * (y - p))
    grad_max = float(np.max(np.abs(grad)))
    if not np.isfinite(grad_max):
        raise RuntimeError(f"{name}: non-finite gradient")
    return beta, iterations, grad_max


def load_data(path):
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8-sig")
    lines = text.splitlines()
    if not lines:
        raise ValueError("data.csv is empty")
    header = [x.strip() for x in lines[0].split(",")]
    if header != EXPECTED_HEADER:
        raise ValueError(f"unexpected data.csv header: {header}")
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) != 10:
            raise ValueError(f"unexpected number of columns: {len(parts)}")
        rows.append([float(x) for x in parts])
    data = np.asarray(rows, dtype=np.float64)
    if data.shape != (N_ROWS, 10):
        raise ValueError(f"unexpected data shape: {data.shape}")
    return data, sha


def treatment_basis(a1, a2, a3):
    one = np.ones_like(a1, dtype=np.float64)
    return np.column_stack((
        one,
        a1,
        a2,
        a3,
        a1 * a2,
        a1 * a3,
        a2 * a3,
        a1 * a2 * a3,
    ))


def build_outcome_designs(a1, a2, a3, x1_0, x2_0):
    base = treatment_basis(a1, a2, a3)
    full = np.column_stack((
        base,
        base * x1_0[:, None],
        base * x2_0[:, None],
    ))
    small = np.column_stack((
        np.ones_like(a1, dtype=np.float64),
        a1,
        a2,
        a3,
        x1_0,
        x2_0,
    ))
    return full, small


def predict_average(beta, model, pattern, n, x1_0, x2_0):
    a1 = np.full(n, float(pattern[0]), dtype=np.float64)
    a2 = np.full(n, float(pattern[1]), dtype=np.float64)
    a3 = np.full(n, float(pattern[2]), dtype=np.float64)
    if model == "full":
        base = treatment_basis(a1, a2, a3)
        Xp = np.column_stack((
            base,
            base * x1_0[:, None],
            base * x2_0[:, None],
        ))
    elif model == "small":
        Xp = np.column_stack((
            np.ones(n, dtype=np.float64),
            a1,
            a2,
            a3,
            x1_0,
            x2_0,
        ))
    else:
        raise ValueError(f"unknown model: {model}")
    return float(np.mean(sigmoid(Xp @ beta)))


def weighted_mean(x, w, mask):
    wm = w[mask]
    denom = float(np.sum(wm, dtype=np.float64))
    if denom == 0.0:
        raise RuntimeError("zero total weight in balance group")
    return float(np.sum(wm * x[mask], dtype=np.float64) / denom)


def compute_balance(w, a1, a2, a3, x2_0):
    return [
        weighted_mean(a1, w, a2 == 1.0) - weighted_mean(a1, w, a2 == 0.0),
        weighted_mean(a2, w, a3 == 1.0) - weighted_mean(a2, w, a3 == 0.0),
        weighted_mean(a1, w, a3 == 1.0) - weighted_mean(a1, w, a3 == 0.0),
        weighted_mean(x2_0, w, a1 == 1.0) - weighted_mean(x2_0, w, a1 == 0.0),
        weighted_mean(x2_0, w, a3 == 1.0) - weighted_mean(x2_0, w, a3 == 0.0),
    ]


def get_peak_bytes():
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            for dll_name, func_name in (
                ("psapi", "GetProcessMemoryInfo"),
                ("kernel32", "K32GetProcessMemoryInfo"),
            ):
                try:
                    dll = ctypes.WinDLL(dll_name, use_last_error=True)
                    func = getattr(dll, func_name)
                    func.argtypes = [
                        wintypes.HANDLE,
                        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                        wintypes.DWORD,
                    ]
                    func.restype = wintypes.BOOL
                    if func(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                        return int(counters.PeakWorkingSetSize)
                except Exception:
                    continue
        except Exception:
            pass
    try:
        import resource
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return rss if sys.platform == "darwin" else rss * 1024
    except Exception:
        pass
    try:
        import tracemalloc
        return int(tracemalloc.get_traced_memory()[1])
    except Exception:
        return 0


def main():
    start = time.perf_counter()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data.csv")
    result_path = os.path.join(base_dir, "result.json")

    data, sha = load_data(data_path)
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"data.csv SHA-256 mismatch: got {sha}")

    X1_0 = data[:, 0]
    X2_0 = data[:, 1]
    A1 = data[:, 2]
    X1_1 = data[:, 3]
    X2_1 = data[:, 4]
    A2 = data[:, 5]
    X1_2 = data[:, 6]
    X2_2 = data[:, 7]
    A3 = data[:, 8]
    Y = data[:, 9]
    n = data.shape[0]

    for name, arr in (("A_1", A1), ("A_2", A2), ("A_3", A3), ("Y_B", Y)):
        if not np.all((arr == 0.0) | (arr == 1.0)):
            raise ValueError(f"{name} is not binary 0/1")

    a1i = A1.astype(np.int64)
    a2i = A2.astype(np.int64)
    a3i = A3.astype(np.int64)
    codes = (a1i << 2) | (a2i << 1) | a3i
    count_array = np.bincount(codes, minlength=8).astype(np.int64)
    counts = {PATTERNS[i]: int(count_array[i]) for i in range(8)}

    ones = np.ones(n, dtype=np.float64)
    X_t1 = np.column_stack((ones, X1_0, X2_0))
    X_t2 = np.column_stack((ones, X1_0, X2_0, A1, X1_1, X2_1))
    X_t3 = np.column_stack((ones, X1_0, X2_0, A1, X1_1, X2_1, A2, X1_2, X2_2))

    beta_t1, iter_t1, grad_t1 = fit_logit(X_t1, A1, name="treatment A_1")
    beta_t2, iter_t2, grad_t2 = fit_logit(X_t2, A2, name="treatment A_2")
    beta_t3, iter_t3, grad_t3 = fit_logit(X_t3, A3, name="treatment A_3")

    treatment = []
    for beta, it, grad in (
        (beta_t1, iter_t1, grad_t1),
        (beta_t2, iter_t2, grad_t2),
        (beta_t3, iter_t3, grad_t3),
    ):
        treatment.append({
            "coef": [float(v) for v in beta],
            "iterations": int(it),
            "gradient": float(grad),
        })

    def observed_prob(X, beta, y):
        p = sigmoid(X @ beta)
        return np.where(y == 1.0, p, 1.0 - p)

    p_obs_1 = observed_prob(X_t1, beta_t1, A1)
    p_obs_2 = observed_prob(X_t2, beta_t2, A2)
    p_obs_3 = observed_prob(X_t3, beta_t3, A3)
    p_prod = p_obs_1 * p_obs_2 * p_obs_3
    if np.any(p_prod <= 0.0) or not np.all(np.isfinite(p_prod)):
        raise RuntimeError("invalid observed-treatment probability product")
    un = 1.0 / p_prod

    q1 = np.empty(n, dtype=np.float64)
    q2 = np.empty(n, dtype=np.float64)
    q3 = np.empty(n, dtype=np.float64)
    count_f = count_array.astype(np.float64)
    n_f = float(n)
    count_a1 = np.array(
        [count_f[0:4].sum(), count_f[4:8].sum()],
        dtype=np.float64,
    )
    count_a12 = np.array(
        [
            count_f[0:2].sum(),
            count_f[2:4].sum(),
            count_f[4:6].sum(),
            count_f[6:8].sum(),
        ],
        dtype=np.float64,
    )
    for code in range(8):
        a1 = (code >> 2) & 1
        a2 = (code >> 1) & 1
        mask = codes == code
        c_a1 = count_a1[a1]
        c_a12 = count_a12[(a1 << 1) | a2]
        c_exact = count_f[code]
        if c_a1 <= 0.0 or c_a12 <= 0.0 or c_exact <= 0.0:
            raise RuntimeError(f"zero count for treatment pattern {PATTERNS[code]}")
        q1[mask] = c_a1 / n_f
        q2[mask] = c_a12 / c_a1
        q3[mask] = c_exact / c_a12
    st = un * q1 * q2 * q3
    one = np.ones(n, dtype=np.float64)

    X_full, X_small = build_outcome_designs(A1, A2, A3, X1_0, X2_0)

    weight_results = {}
    for wname, w in (("un", un), ("st", st), ("one", one)):
        beta_full, iter_full, grad_full = fit_logit(
            X_full, Y, w, name=f"{wname} full"
        )
        beta_small, iter_small, grad_small = fit_logit(
            X_small, Y, w, name=f"{wname} small"
        )
        pred_full = [
            predict_average(beta_full, "full", pat, n, X1_0, X2_0)
            for pat in PATTERNS
        ]
        pred_small = [
            predict_average(beta_small, "small", pat, n, X1_0, X2_0)
            for pat in PATTERNS
        ]
        balance = compute_balance(w, A1, A2, A3, X2_0)
        weight_results[wname] = {
            "full": {
                "coef": [float(v) for v in beta_full],
                "iterations": int(iter_full),
                "gradient": float(grad_full),
                "pred": pred_full,
            },
            "small": {
                "coef": [float(v) for v in beta_small],
                "iterations": int(iter_small),
                "gradient": float(grad_small),
                "pred": pred_small,
            },
            "balance": balance,
            "sum": float(np.sum(w, dtype=np.float64)),
            "min": float(np.min(w)),
            "max": float(np.max(w)),
            "sum_sq": float(np.sum(w * w, dtype=np.float64)),
        }

    peak_bytes = get_peak_bytes()
    seconds = time.perf_counter() - start
    result = {
        "data_sha256": sha,
        "counts": counts,
        "treatment": treatment,
        "un": weight_results["un"],
        "st": weight_results["st"],
        "one": weight_results["one"],
        "peak_bytes": int(peak_bytes),
        "seconds": float(seconds),
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print("result.json written; all fits converged")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
