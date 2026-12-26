import os
import sys
import time

# Enforce single-threaded execution before importing numpy.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_var] = "1"

import itertools
import json
import numpy as np

GROUPS = [f"{i}{j}" for i in range(6) for j in range(3)]
NAMES = (0, 1, 2)
ORDERS = list(itertools.permutations(NAMES))
S_THRESHOLD = 1e-12
N_ROWS = 8
N_COLS = 24


class MissingInputError(Exception):
    pass


class ValidationError(Exception):
    pass


def validate_inputs(model_dir):
    if not os.path.isdir(model_dir):
        raise MissingInputError(f"缺少模型子目录 {model_dir}")

    missing = []
    for g in GROUPS:
        for ext in ("npz", "json"):
            path = os.path.join(model_dir, f"{g}.{ext}")
            if not os.path.isfile(path):
                missing.append(f"{g}.{ext}")
    if missing:
        raise MissingInputError("缺少输入文件: " + ", ".join(missing))

    layer_names = None
    dims = {}
    scores = {}

    for g in GROUPS:
        npz_path = os.path.join(model_dir, f"{g}.npz")
        json_path = os.path.join(model_dir, f"{g}.json")

        with np.load(npz_path, allow_pickle=False) as z:
            keys = list(z.files)
            if len(keys) != 4:
                raise ValidationError(f"{g}.npz 层数不是4: {keys}")
            if layer_names is None:
                layer_names = keys
            elif set(keys) != set(layer_names):
                raise ValidationError(
                    f"{g}.npz 层名不一致: {keys} vs {layer_names}"
                )
            for layer in layer_names:
                arr = z[layer]
                if arr.dtype != np.float32:
                    raise ValidationError(
                        f"{g}.npz[{layer}] dtype={arr.dtype}, 非 float32"
                    )
                if arr.ndim != 2 or arr.shape[0] != 200 or arr.shape[1] <= 0:
                    raise ValidationError(
                        f"{g}.npz[{layer}] shape={arr.shape}, 非 (200,d)"
                    )
                d = int(arr.shape[1])
                if layer in dims and dims[layer] != d:
                    raise ValidationError(
                        f"{g}.npz[{layer}] d={d}, 与其它组不一致 {dims[layer]}"
                    )
                dims[layer] = d

        with open(json_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict) or "answers" not in obj:
            raise ValidationError(f"{g}.json 缺少 answers")
        answers = obj["answers"]
        if not isinstance(answers, list) or len(answers) != N_ROWS * N_COLS:
            raise ValidationError(f"{g}.json answers 数量不是192")

        score = np.empty((N_ROWS, N_COLS), dtype=np.float64)
        for idx, entry in enumerate(answers):
            if not isinstance(entry, dict):
                raise ValidationError(f"{g}.json answers[{idx}] 非对象")
            b, c = divmod(idx, N_COLS)
            expected_row = g + format(b, "03b")
            if entry.get("row") != expected_row:
                raise ValidationError(
                    f"{g}.json answers[{idx}] row={entry.get('row')!r}, "
                    f"期望 {expected_row!r}"
                )
            col = entry.get("col")
            if isinstance(col, bool) or not isinstance(col, int) or col != c:
                raise ValidationError(
                    f"{g}.json answers[{idx}] col={col!r}, 期望 {c}"
                )
            if "difference" not in entry:
                raise ValidationError(f"{g}.json answers[{idx}] 缺少 difference")
            raw = entry["difference"]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValidationError(
                    f"{g}.json answers[{idx}] difference 非数值: {raw!r}"
                )
            val = float(raw)
            if not np.isfinite(val):
                raise ValidationError(
                    f"{g}.json answers[{idx}] difference 非有限: {raw!r}"
                )
            score[b, c] = val
        scores[g] = score

    return layer_names, dims, scores


def compute_projection(model_dir, layer_names, dims, scores):
    by_group = {g: {} for g in GROUPS}
    scale = {layer: [None] * 6 for layer in layer_names}
    b_values = np.arange(N_ROWS, dtype=np.int64)

    for layer in layer_names:
        d = dims[layer]
        high_sums = []
        low_sums = []
        high_counts = []
        low_counts = []
        test_features = {}

        for k in range(6):
            order = ORDERS[k]
            hs = np.zeros(d, dtype=np.float64)
            ls = np.zeros(d, dtype=np.float64)
            hc = 0
            lc = 0

            for j in range(3):
                g = f"{k}{j}"
                npz_path = os.path.join(model_dir, f"{g}.npz")
                with np.load(npz_path, allow_pickle=False) as z:
                    arr = z[layer]
                    if (
                        arr.dtype != np.float32
                        or arr.shape != (200, d)
                    ):
                        raise ValidationError(
                            f"{g}.npz[{layer}] shape/dtype 异常: "
                            f"{arr.shape}/{arr.dtype}"
                        )
                    feat = arr.reshape(N_ROWS, 25, d)
                    test_features[(k, j)] = feat[:, 1:25, :].copy()

                    for ring in range(2):
                        for a in range(3):
                            c = 12 * ring + a
                            col = feat[:, c + 1, :]  # (8, d)
                            pos = order.index(a)
                            bits = ((b_values >> (2 - pos)) & 1).astype(bool)
                            nh = int(bits.sum())
                            nl = N_ROWS - nh
                            if nh != 4 or nl != 4:
                                raise ValidationError("行高低位划分异常")
                            hs += col[bits].astype(np.float64).sum(axis=0)
                            ls += col[~bits].astype(np.float64).sum(axis=0)
                            hc += nh
                            lc += nl

            if hc != 72 or lc != 72:
                raise ValidationError(
                    f"正文序 {k} 高低计数异常: {hc}/{lc}"
                )
            high_sums.append(hs)
            low_sums.append(ls)
            high_counts.append(hc)
            low_counts.append(lc)

        for i in range(6):
            total_h = sum(high_counts[k] for k in range(6) if k != i)
            total_l = sum(low_counts[k] for k in range(6) if k != i)
            if total_h != 360 or total_l != 360:
                raise ValidationError(
                    f"折 {i} 高低堆大小异常: {total_h}/{total_l}"
                )

            sh = np.zeros(d, dtype=np.float64)
            sl = np.zeros(d, dtype=np.float64)
            for k in range(6):
                if k == i:
                    continue
                sh += high_sums[k]
                sl += low_sums[k]

            p1 = sh / float(total_h)
            p0 = sl / float(total_l)
            delta = p1 - p0
            m = (p1 + p0) / 2.0
            s = float(np.dot(delta, delta))
            if not np.isfinite(s):
                raise ValidationError(f"层 {layer} 折 {i} s 非有限")
            scale[layer][i] = s

            for j in range(3):
                g = f"{i}{j}"
                if s <= S_THRESHOLD:
                    proj = np.zeros((N_ROWS, N_COLS), dtype=np.float64)
                else:
                    f64 = np.asarray(test_features[(i, j)], dtype=np.float64)
                    diff = f64 - m[None, None, :]
                    proj = (diff @ delta) / s
                    if not np.all(np.isfinite(proj)):
                        raise ValidationError(
                            f"层 {layer} 组 {g} 投影非有限"
                        )
                by_group[g][layer] = proj.tolist()

        del test_features
        del high_sums
        del low_sums

    for g in GROUPS:
        by_group[g]["score"] = scores[g].tolist()

    return {"scale": scale, "by_group": by_group}


def main():
    t0 = time.perf_counter()
    model = sys.argv[1] if len(sys.argv) == 2 else ""

    try:
        if not model:
            raise ValidationError("用法: python -B project.py MODEL")
        if "/" in model or "\\" in model or model in (".", ".."):
            raise ValidationError(f"非法 MODEL 参数: {model!r}")

        out_path = model + ".json"
        if os.path.exists(out_path):
            raise ValidationError(f"输出已存在，禁止覆盖: {out_path}")

        layer_names, dims, scores = validate_inputs(model)
        result = compute_projection(model, layer_names, dims, scores)
        payload = json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )

        fd = os.open(
            out_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o666,
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)

        elapsed = time.perf_counter() - t0
        n_layers = len(layer_names)
        projected = len(GROUPS) * n_layers * N_ROWS * N_COLS
        score_n = len(GROUPS) * N_ROWS * N_COLS
        total = projected + score_n
        print(
            f"{model}: groups={len(GROUPS)} layers={n_layers} "
            f"entries={total} (projected={projected}, score={score_n}) "
            f"elapsed={elapsed:.3f}s exception=none"
        )
        return 0
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        if isinstance(exc, MissingInputError):
            kind = "missing_input"
        else:
            kind = type(exc).__name__
        print(
            f"{model or '<empty>'}: processed=0 elapsed={elapsed:.3f}s "
            f"exception={kind}: {exc}"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
