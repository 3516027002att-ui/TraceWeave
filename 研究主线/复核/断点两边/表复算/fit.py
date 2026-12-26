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

import gc
import json
import math
import time

import psutil
import numpy as np
import pandas as pd

START = time.monotonic()
DATA_PATH = "hansen_dwi.dta"
OUT_PATH = "fits.json"
FIELDS = ["bac1", "white", "male", "aged", "acc", "recidivism"]
DEP_VARS = ["white", "male", "aged", "acc", "recidivism"]
SPECS = [
    "x0",
    "xl",
    "xh",
    "xd",
    "xld",
    "raw",
    "f32",
    "early",
    "late",
    "dist",
    "tol",
    "rx",
    "center",
]
WINDOWS = {
    "wide": (0.05, 0.030, 0.130),
    "narrow": (0.025, 0.055, 0.105),
}
WORKINGSET_LIMIT = 650 * 1024 * 1024
AVAILABLE_MIN = 2200 * 1024 * 1024
TIME_LIMIT = 15.0 * 60.0
PROCESS = psutil.Process()


def guard(tag):
    elapsed = time.monotonic() - START
    if elapsed > TIME_LIMIT:
        raise TimeoutError(f"time limit exceeded at {tag}: {elapsed:.3f}s")
    available = psutil.virtual_memory().available
    if available < AVAILABLE_MIN:
        raise MemoryError(
            f"available memory below 2200 MiB at {tag}: {available / (1024 * 1024):.1f} MiB"
        )
    working_set = PROCESS.memory_info().rss
    if working_set > WORKINGSET_LIMIT:
        raise MemoryError(
            f"working set above 650 MiB at {tag}: {working_set / (1024 * 1024):.1f} MiB"
        )


def make_vars(spec, h, low, high, r, b):
    c08 = np.float64(0.08)
    if spec == "x0":
        lo = b >= np.float64(low)
        hi = b <= np.float64(high)
        d = b >= c08
        x = b - c08
    elif spec == "xl":
        lo = b > np.float64(low)
        hi = b <= np.float64(high)
        d = b >= c08
        x = b - c08
    elif spec == "xh":
        lo = b >= np.float64(low)
        hi = b < np.float64(high)
        d = b >= c08
        x = b - c08
    elif spec == "xd":
        lo = b >= np.float64(low)
        hi = b <= np.float64(high)
        d = b > c08
        x = b - c08
    elif spec == "xld":
        lo = b > np.float64(low)
        hi = b <= np.float64(high)
        d = b > c08
        x = b - c08
    elif spec == "raw":
        lo = r >= np.float64(low)
        hi = r <= np.float64(high)
        d = r >= c08
        x = r - c08
    elif spec == "f32":
        r32 = r.astype(np.float32)
        lo = r32 >= np.float32(low)
        hi = r32 <= np.float32(high)
        d = r32 >= np.float32(0.08)
        x = r - c08
    elif spec == "early":
        lo = r >= np.float64(low)
        hi = r <= np.float64(high)
        d = b >= c08
        x = b - c08
    elif spec == "late":
        lo = b >= np.float64(low)
        hi = b <= np.float64(high)
        d = r >= c08
        x = b - c08
    elif spec == "dist":
        x = b - c08
        lo = x >= -np.float64(h)
        hi = x <= np.float64(h)
        d = b >= c08
    elif spec == "tol":
        x = b - c08
        lo = x >= (-np.float64(h) - np.float64(1e-12))
        hi = x <= (np.float64(h) + np.float64(1e-12))
        d = b >= c08
    elif spec == "rx":
        lo = b >= np.float64(low)
        hi = b <= np.float64(high)
        d = b >= c08
        x = r - c08
    elif spec == "center":
        lo = b >= np.float64(low)
        hi = b <= np.float64(high)
        d = b >= c08
        x = b
    else:
        raise ValueError(f"unknown specification: {spec}")
    return lo, hi, d, x


def ols_hc1(y, z):
    n, p = z.shape
    ztz = z.T @ z
    zty = z.T @ y
    beta = np.linalg.solve(ztz, zty)
    resid = y - z @ beta
    bread = np.linalg.inv(ztz)
    meat = z.T @ (z * (resid * resid)[:, None])
    cov = (np.float64(n) / np.float64(n - p)) * (bread @ meat @ bread)
    se = np.sqrt(np.diag(cov))
    vals = [
        float(np.mean(y)),
        float(beta[0]),
        float(beta[1]),
        float(se[0]),
        float(se[1]),
    ]
    if not all(math.isfinite(v) for v in vals):
        raise FloatingPointError("non-finite regression output")
    return vals


def main():
    guard("start")
    if os.path.exists(OUT_PATH):
        raise FileExistsError(f"{OUT_PATH} already exists; refusing to overwrite")

    df = pd.read_stata(DATA_PATH, columns=FIELDS, convert_categoricals=False)
    count = int(len(df))
    guard("after-read")

    r = df["bac1"].to_numpy(dtype=np.float32, copy=True).astype(np.float64)
    b = np.round(r, 3)
    ys = {
        name: df[name].to_numpy(dtype=np.float64, copy=True)
        for name in DEP_VARS
    }
    del df
    gc.collect()
    guard("after-extract")

    result = {}
    for window_name, (h, low, high) in WINDOWS.items():
        window_result = {}
        for spec in SPECS:
            guard(f"{window_name}:{spec}:begin")
            lo, hi, d, x = make_vars(spec, h, low, high, r, b)
            selected = lo & hi
            n = int(np.count_nonzero(selected))
            nt = int(np.count_nonzero(d[selected]))
            xv = x[selected]
            dv = d[selected].astype(np.float64)
            ones = np.ones(n, dtype=np.float64)
            dx = dv * xv
            z = np.column_stack((ones, dv, xv, dx))

            fits = []
            for dep in DEP_VARS:
                yv = ys[dep][selected]
                fits.append(ols_hc1(yv, z))

            yv = ys["recidivism"][selected]
            x2 = xv * xv
            dx2 = dv * x2
            z_ext = np.column_stack((ones, dv, xv, dx, x2, dx2))
            fits.append(ols_hc1(yv, z_ext))
            guard(f"{window_name}:{spec}:end")

            window_result[spec] = {
                "n": n,
                "nt": nt,
                "fits": fits,
            }
        result[window_name] = window_result

    payload = {
        "wide": result["wide"],
        "narrow": result["narrow"],
        "count": count,
    }
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    guard("before-write")
    with open(OUT_PATH, "x", encoding="utf-8") as fh:
        fh.write(text)
    guard("after-write")


if __name__ == "__main__":
    main()
