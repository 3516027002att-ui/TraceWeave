import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import itertools
import json
from pathlib import Path

import psutil

_AVAIL_LIMIT = 2100 * 1024 * 1024
_RSS_LIMIT = 500 * 1024 * 1024
_PROCESS = psutil.Process()


def _check_memory():
    if psutil.virtual_memory().available < _AVAIL_LIMIT:
        raise MemoryError("available physical memory below 2100 MiB")
    if _PROCESS.memory_info().rss >= _RSS_LIMIT:
        raise MemoryError("process memory is not below 500 MiB")


_check_memory()

import numpy as np

_check_memory()

_MODELS = ("dec", "qwen", "bloom", "smol")


def _sum_lp(lp, a, b):
    start, stop, step = slice(a, b).indices(len(lp))
    total = 0.0
    for value in itertools.islice(lp, start, stop, step):
        total += float(value)
    return total


def _sqdist(u, v):
    diff = u - v
    return float(np.sum(diff * diff, dtype=np.float64))


def main():
    result = {}

    for model in _MODELS:
        model_entries = []

        for c in range(3):
            _check_memory()
            base = 4 * c
            s_by_file = []
            slices_by_file = []
            layers_order = []
            seen_layers = set()

            for idx in range(base, base + 4):
                json_path = Path(model) / f"{idx:03d}.json"
                with open(json_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)

                layers = data["layers"]
                for layer in layers:
                    if layer not in seen_layers:
                        seen_layers.add(layer)
                        layers_order.append(layer)

                refs = data["refs"]
                lp = data["lp"]
                s_file = []
                sl_file = []

                for q in range(16):
                    r0 = refs[3 * q]
                    r1 = refs[3 * q + 1]
                    r2 = refs[3 * q + 2]

                    sl_file.append((r0[2], r0[3]))
                    s1 = _sum_lp(lp, r1[2], r1[3])
                    s2 = _sum_lp(lp, r2[2], r2[3])
                    s = s1 - s2
                    if q >= 4 and q % 4 >= 2:
                        s = -s
                    s_file.append(s)

                s_by_file.append(s_file)
                slices_by_file.append(sl_file)
                del data, layers, refs, lp

            entries = []
            for q in range(16):
                ss = [s_by_file[f][q] for f in range(4)]
                s00, s01, s10, s11 = ss

                if q % 2 == 0:
                    m_val = min(s00, s01) - max(s10, s11)
                    p_val = min(s00 - s10, s01 - s11)
                else:
                    m_val = min(s00, s10) - max(s01, s11)
                    p_val = min(s00 - s01, s10 - s11)

                h_s = ((s00 - s10) ** 2 + (s01 - s11) ** 2) / 2.0
                g_s = ((s00 - s01) ** 2 + (s10 - s11) ** 2) / 2.0

                item = [c, q, ss, m_val, p_val, [h_s, g_s], {}]
                entries.append(item)
                model_entries.append(item)

            npz_files = []
            try:
                for idx in range(base, base + 4):
                    npz_path = Path(model) / f"{idx:03d}.npz"
                    npz_files.append(np.load(npz_path, allow_pickle=False))

                for layer in layers_order:
                    _check_memory()
                    xs_per_file = []

                    for f in range(4):
                        _check_memory()
                        mat = npz_files[f][str(layer)]
                        try:
                            _check_memory()
                            sls = slices_by_file[f]
                            xs = []
                            for q in range(16):
                                a, b = sls[q]
                                x = np.mean(mat[a:b], axis=0, dtype=np.float64)
                                xs.append(x)
                            xs_per_file.append(xs)
                        finally:
                            del mat

                    for q in range(16):
                        x00 = xs_per_file[0][q]
                        x01 = xs_per_file[1][q]
                        x10 = xs_per_file[2][q]
                        x11 = xs_per_file[3][q]

                        h_x = (_sqdist(x00, x10) + _sqdist(x01, x11)) / 2.0
                        g_x = (_sqdist(x00, x01) + _sqdist(x10, x11)) / 2.0
                        entries[q][6][str(layer)] = [h_x, g_x]

                    del xs_per_file
            finally:
                for npz_file in npz_files:
                    npz_file.close()

        result[model] = model_entries

    _check_memory()
    text = json.dumps(
        result,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    with open("scores.json", "x", encoding="utf-8") as out:
        out.write(text)


if __name__ == "__main__":
    main()
