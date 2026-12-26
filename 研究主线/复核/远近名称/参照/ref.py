import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import numpy as np
import psutil


ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["dec", "qwen", "bloom", "smol"]
BATCHES = [f"{i:03d}" for i in range(37)]
TITLES = [
    "Automotive vehicles, parts, and engines",
    "Capital goods",
    "Consumer goods",
    "Industrial supplies and materials",
    "Category",
]
TITLE_TO_IDX = {t: i for i, t in enumerate(TITLES)}
MODES = ["raw", "match", "isolate", "fixed", "next", "all"]
MIN_AVAILABLE = 2200 * 1024 * 1024
MAX_PEAK = 480 * 1024 * 1024

PROC = psutil.Process()
PEAK_RSS = 0


def check_memory():
    global PEAK_RSS
    avail = psutil.virtual_memory().available
    if avail < MIN_AVAILABLE:
        raise RuntimeError(
            f"available memory {avail / 1048576:.1f} MiB < 2200 MiB"
        )
    rss = PROC.memory_info().rss
    if rss > PEAK_RSS:
        PEAK_RSS = rss
    if PEAK_RSS > MAX_PEAK:
        raise RuntimeError(
            f"process peak rss {PEAK_RSS / 1048576:.1f} MiB > 480 MiB"
        )


def month_key(m):
    y, mo = m.split("-")
    return int(y), int(mo)


def group_sort_key(mj):
    m, j = mj
    return (*month_key(m), j)


def load_cases():
    with open(os.path.join(ROOT, "cases.json"), "r", encoding="utf-8") as f:
        cases = json.load(f)
    if sorted(cases.keys()) != BATCHES:
        raise ValueError("cases.json batch keys mismatch")

    groups = set()
    for g in BATCHES:
        entries = cases[g]
        if not isinstance(entries, list):
            raise ValueError(f"cases[{g}] is not a list")
        for e in entries:
            if not isinstance(e, list) or len(e) != 7:
                raise ValueError(f"cases[{g}] entry malformed")
            m, j, r, p, text, l, w = e
            groups.add((m, int(j)))

    all_groups = sorted(groups, key=group_sort_key)
    train = [
        mj
        for mj in all_groups
        if (2024, 7) <= month_key(mj[0]) <= (2024, 12)
    ]
    test = [
        mj
        for mj in all_groups
        if (2025, 1) <= month_key(mj[0]) <= (2025, 6)
    ]
    if len(all_groups) != 82:
        raise ValueError(f"expected 82 groups, got {len(all_groups)}")
    if len(train) != 44:
        raise ValueError(f"expected 44 train groups, got {len(train)}")
    if len(test) != 38:
        raise ValueError(f"expected 38 test groups, got {len(test)}")
    if len(train) + len(test) != len(all_groups):
        raise ValueError("unexpected month outside two half-years")
    return cases, train, test


def entry_key(m, j, r, p):
    if r == "I":
        if p != "":
            raise ValueError(f"I entry has non-empty title: {p!r}")
        return (m, j, "I", "")
    if r not in ("A", "B", "C"):
        raise ValueError(f"unexpected r: {r!r}")
    if p in TITLE_TO_IDX:
        return (m, j, r, p)
    return None


def get_x(vectors, m, j, r, p_idx):
    return vectors[(m, j, r, TITLES[p_idx])]


def reference_vector(mode, vectors, group_list, gi, m, j, r, dim):
    if mode == "raw":
        return np.zeros(dim, dtype=np.float64)
    if mode == "match":
        return get_x(vectors, m, j, r, 4)
    if mode == "isolate":
        return vectors[(m, j, "I", "")]
    if mode == "fixed":
        return get_x(vectors, m, j, "B", 4)
    if mode == "next":
        m2, j2 = group_list[(gi + 1) % len(group_list)]
        return get_x(vectors, m2, j2, r, 4)
    if mode == "all":
        acc = get_x(vectors, m, j, r, 0).copy()
        for p in range(1, 4):
            acc += get_x(vectors, m, j, r, p)
        acc /= 4.0
        return acc
    raise ValueError(f"unknown mode: {mode}")


def compute_layer(vectors, train, test, dim):
    mode_rows = {}
    for mode in MODES:
        centers = np.empty((4, dim), dtype=np.float64)
        for p in range(4):
            acc = np.zeros(dim, dtype=np.float64)
            for gi, (m, j) in enumerate(train):
                r = "B"
                a = reference_vector(mode, vectors, train, gi, m, j, r, dim)
                x = get_x(vectors, m, j, r, p)
                acc += x - a
            centers[p] = acc / float(len(train))
        if not np.all(np.isfinite(centers)):
            raise ValueError(f"non-finite center in mode {mode}")

        rows = []
        for gi, (m, j) in enumerate(test):
            for r in ("A", "B", "C"):
                a = reference_vector(mode, vectors, test, gi, m, j, r, dim)
                for p in range(4):
                    v = get_x(vectors, m, j, r, p) - a
                    d = []
                    for k in range(4):
                        diff = v - centers[k]
                        d.append(float(np.sum(diff * diff, dtype=np.float64)))
                    if not all(np.isfinite(x) for x in d):
                        raise ValueError(f"non-finite distance mode {mode}")
                    diffs = [
                        float(d[0] - d[0]),
                        float(d[1] - d[0]),
                        float(d[2] - d[0]),
                        float(d[3] - d[0]),
                    ]
                    rows.append([m, int(j), r, int(p), diffs])

        if len(rows) != 456:
            raise ValueError(f"expected 456 rows, got {len(rows)}")
        mode_rows[mode] = rows
    return mode_rows


def verify_layer_vectors(vectors, all_groups, dim):
    expected = []
    for m, j in all_groups:
        for r in ("A", "B", "C"):
            for p in TITLES:
                expected.append((m, j, r, p))
        expected.append((m, j, "I", ""))
    if len(vectors) != len(expected):
        raise ValueError(
            f"vector count mismatch: {len(vectors)} vs {len(expected)}"
        )
    for key in expected:
        if key not in vectors:
            raise KeyError(f"missing vector {key}")
        v = vectors[key]
        if v.shape != (dim,) or v.dtype != np.float64:
            raise ValueError(f"bad vector shape/dtype for {key}")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"non-finite vector for {key}")


def main():
    check_memory()
    cases, train, test = load_cases()
    all_groups = sorted(set(train) | set(test), key=group_sort_key)

    result = {}
    for model in MODELS:
        vectors_by_layer = {}
        layers = None
        for g in BATCHES:
            check_memory()
            entries = cases[g]
            jpath = os.path.join(ROOT, "new", model, g + ".json")
            with open(jpath, "r", encoding="utf-8") as f:
                bj = json.load(f)
            if bj.get("key") != model or bj.get("g") != g:
                raise ValueError(f"batch metadata mismatch: {model}/{g}")
            refs = bj.get("refs")
            if not isinstance(refs, list) or len(refs) != len(entries):
                raise ValueError(f"refs length mismatch: {model}/{g}")

            npath = os.path.join(ROOT, "new", model, g + ".npz")
            with np.load(npath, allow_pickle=False) as z:
                z_layers = list(z.keys())
                if layers is None:
                    layers = sorted(z_layers, key=int)
                    for layer in layers:
                        vectors_by_layer[layer] = {}
                elif sorted(z_layers, key=int) != layers:
                    raise ValueError(f"layer mismatch: {model}/{g}")

                obs_count = len(bj.get("obs", []))
                for layer in layers:
                    arr = z[layer]
                    nrows, dim = arr.shape
                    if nrows != obs_count:
                        raise ValueError(
                            f"row/obs mismatch: {model}/{g}/{layer}"
                        )
                    dest = vectors_by_layer[layer]
                    for idx, e in enumerate(entries):
                        m, j, r, p, text, l, w = e
                        key = entry_key(m, int(j), r, p)
                        if key is None:
                            continue
                        l_ref, w_ref, a, b = refs[idx]
                        if not (
                            isinstance(a, int)
                            and isinstance(b, int)
                            and 0 <= a < b <= nrows
                        ):
                            raise ValueError(
                                f"bad slice {model}/{g}/{layer}/{idx}: "
                                f"{a}:{b} nrows={nrows}"
                            )
                        vec = arr[a:b].astype(np.float64).mean(axis=0)
                        if key in dest:
                            raise ValueError(f"duplicate vector {key}")
                        dest[key] = vec
                    del arr
            del bj

        if layers is None or len(layers) != 4:
            raise ValueError(f"expected 4 layers for {model}, got {layers}")

        result[model] = {}
        for layer in layers:
            vectors = vectors_by_layer[layer]
            dim = next(iter(vectors.values())).shape[0]
            verify_layer_vectors(vectors, all_groups, dim)
            mode_rows = compute_layer(vectors, train, test, dim)
            result[model][layer] = mode_rows
            del vectors_by_layer[layer]
        del vectors_by_layer
        check_memory()

    for model in MODELS:
        for layer in result[model]:
            for mode in MODES:
                rows = result[model][layer][mode]
                if len(rows) != 456:
                    raise ValueError(
                        f"leaf row count {model}/{layer}/{mode}: {len(rows)}"
                    )
                if rows[0][2] != "A" or rows[-1][3] != 3:
                    raise ValueError(f"row ordering error {model}/{layer}/{mode}")

    out_path = os.path.join(ROOT, "ref.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
    check_memory()


if __name__ == "__main__":
    main()
