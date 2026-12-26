import os

# 必须在导入 numpy 之前固定为单线程。
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import gc
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import psutil


ROOT = Path.cwd()
MODELS = ("dec", "qwen", "bloom", "smol")
BATCHES = 32
SEGMENTS_PER_BATCH = 4
QUESTIONS = 8
N = BATCHES * SEGMENTS_PER_BATCH
TRAIN_N = 16
RSS_LIMIT = 500 * 1024 * 1024
AVAIL_LIMIT = 1700 * 1024 * 1024
LS_RTOL = 1e-8
MEAN_NORM2_TOL = 1e-12


class AnomalyStop(Exception):
    def __init__(self, file_label, count, anomaly):
        self.file_label = file_label
        self.count = count
        self.anomaly = anomaly
        super().__init__(f"文件={file_label}; 条数={count}; 异常={anomaly}")


def stop(file_label, count, anomaly):
    raise AnomalyStop(file_label, count, anomaly)


class ResourceGuard:
    def __init__(self):
        self.proc = psutil.Process()
        self.peak_rss = 0
        self.min_avail = None

    def check(self, file_label, count):
        try:
            rss = int(self.proc.memory_info().rss)
            avail = int(psutil.virtual_memory().available)
        except Exception as exc:
            stop(file_label, count, f"内存状态读取失败: {type(exc).__name__}: {exc}")

        self.peak_rss = max(self.peak_rss, rss)
        self.min_avail = avail if self.min_avail is None else min(self.min_avail, avail)

        issues = []
        if rss >= RSS_LIMIT:
            issues.append(f"自身RSS={rss / 1048576:.3f}MiB达到/超过500MiB")
        if avail < AVAIL_LIMIT:
            issues.append(f"系统可用内存={avail / 1048576:.3f}MiB低于1700MiB")
        if issues:
            stop(file_label, count, "; ".join(issues))


def load_json_file(path, file_label, guard, count_hint):
    guard.check(file_label, count_hint)
    if not path.is_file():
        stop(file_label, 0, "文件不存在")
    try:
        with path.open("r", encoding="utf-8") as h:
            return json.load(h)
    except Exception as exc:
        stop(file_label, 0, f"JSON读取失败: {type(exc).__name__}: {exc}")


def parse_label_row(body, row_index):
    if not isinstance(body, str) or not body.strip():
        stop("inputs.json", row_index + 1, "body为空或类型异常")
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", body.strip()) if part.strip()]
    if not sentences:
        stop("inputs.json", row_index + 1, "body无句子")
    last = sentences[-1]
    low = last.lower()

    inc = ("increased" in low) or ("rise" in low)
    dec = ("decreased" in low) or ("fall" in low)
    if inc == dec:
        stop("inputs.json", row_index + 1, f"末句增减词异常: {last!r}")
    d = 1 if inc else -1

    if "estimate" in low:
        r = 1
    elif "quarter" in low:
        r = -1
    else:
        stop("inputs.json", row_index + 1, f"末句比较对象异常: {last!r}")

    exp = "exports" in low
    imp = "imports" in low
    if exp == imp:
        stop("inputs.json", row_index + 1, f"末句分项异常: {last!r}")
    s = 1 if exp else -1

    larger = ("more" in low) or ("larger" in low)
    smaller = ("less" in low) or ("smaller" in low)
    if larger == smaller:
        stop("inputs.json", row_index + 1, f"末句幅度词异常: {last!r}")
    m = 1 if larger else -1

    z = d * m
    y = s * z
    return d, r, s, m, z, y


def load_inputs_and_labels(guard):
    label_file = "inputs.json"
    obj = load_json_file(ROOT / label_file, label_file, guard, N)
    if not isinstance(obj, list):
        stop(label_file, 0, "顶层不是数组")
    if len(obj) != N:
        stop(label_file, len(obj), f"段数不是{N}")

    labels = np.empty((N, 6), dtype=np.int64)
    ids = []
    for i, rec in enumerate(obj):
        if not isinstance(rec, dict):
            stop(label_file, i + 1, "记录不是对象")
        rid = rec.get("id")
        if not isinstance(rid, str) or not rid:
            stop(label_file, i + 1, f"id异常: {rid!r}")
        ids.append(rid)
        prompts = rec.get("prompts")
        if not isinstance(prompts, list) or len(prompts) != QUESTIONS:
            cnt = len(prompts) if isinstance(prompts, list) else 0
            stop(label_file, cnt, f"第{i}段题数不是{QUESTIONS}")
        labels[i] = parse_label_row(rec.get("body"), i)

    if len(set(ids)) != N:
        stop(label_file, N, f"id不唯一: 唯一数={len(set(ids))}")

    possible = set()
    for d in (-1, 1):
        for r in (-1, 1):
            for s in (-1, 1):
                for m in (-1, 1):
                    z = d * m
                    y = s * z
                    possible.add((d, r, s, m, z, y))
    train_tuples = [tuple(int(v) for v in labels[i]) for i in range(TRAIN_N)]
    if (
        len(train_tuples) != TRAIN_N
        or len(set(train_tuples)) != 16
        or set(train_tuples) != possible
    ):
        stop(
            label_file,
            len(train_tuples),
            f"前16条训练标签未恰好覆盖16种组合: 唯一数={len(set(train_tuples))}",
        )

    return labels, ids


def validate_model_dir(model):
    model_dir = ROOT / model
    if not model_dir.is_dir():
        stop(model, 0, "模型目录不存在")
    try:
        names = sorted(os.listdir(model_dir))
    except Exception as exc:
        stop(model, 0, f"目录读取失败: {type(exc).__name__}: {exc}")

    expected = []
    for b in range(BATCHES):
        expected.append(f"{b:03d}.json")
        expected.append(f"{b:03d}.npz")
    expected_set = set(expected)
    actual_set = set(names)
    if len(names) != len(expected) or actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        stop(
            model,
            len(names),
            f"文件集合异常: 缺少数={len(missing)}, 多余数={len(extra)}, 缺少={missing[:5]}, 多余={extra[:5]}",
        )


def load_scores(model, input_ids, guard):
    scores8 = np.empty((N, QUESTIONS), dtype=np.float64)
    for b in range(BATCHES):
        fname = f"{b:03d}.json"
        label = f"{model}/{fname}"
        obj = load_json_file(ROOT / model / fname, label, guard, BATCHES)
        if not isinstance(obj, dict):
            stop(label, 0, "JSON顶层不是对象")
        meta = obj.get("meta")
        if (
            not isinstance(meta, dict)
            or meta.get("key") != model
            or meta.get("g") != f"{b:03d}"
        ):
            stop(label, 1, "meta的key或g与文件名不符")
        answers = obj.get("answers")
        if not isinstance(answers, list):
            stop(label, 0, "answers不是数组")
        if len(answers) != SEGMENTS_PER_BATCH * QUESTIONS:
            stop(label, len(answers), f"answers条数不是{SEGMENTS_PER_BATCH * QUESTIONS}")

        for idx, ans in enumerate(answers):
            if not isinstance(ans, dict):
                stop(label, idx + 1, "answer不是对象")
            seg_idx = idx // QUESTIONS
            q_idx = idx % QUESTIONS
            row_idx = b * SEGMENTS_PER_BATCH + seg_idx
            if ans.get("row") != input_ids[row_idx] or ans.get("col") != q_idx:
                stop(
                    label,
                    idx + 1,
                    f"answer顺序异常: row={ans.get('row')!r}, col={ans.get('col')!r}, 期望row={input_ids[row_idx]!r}, col={q_idx}",
                )
            if "difference" not in ans:
                stop(label, idx + 1, "缺少difference")
            val = ans["difference"]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                stop(label, idx + 1, f"difference类型异常: {type(val).__name__}")
            fv = float(val)
            if not math.isfinite(fv):
                stop(label, idx + 1, f"difference非有限: {val!r}")
            scores8[row_idx, q_idx] = fv
        guard.check(label, len(answers))
    return scores8


def make_score4(scores8):
    scores4 = np.empty((N, 4), dtype=np.float64)
    for p in range(4):
        scores4[:, p] = scores8[:, 2 * p] - scores8[:, 2 * p + 1]
    return scores4


def get_layer_keys(model, guard):
    path = ROOT / model / "000.npz"
    label = f"{model}/000.npz"
    guard.check(label, 36)
    if not path.is_file():
        stop(label, 0, "文件不存在")
    try:
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.files)
            if len(keys) != 4:
                stop(label, len(keys), f"层键数不是4: {keys}")
            try:
                layer_nums = [int(k) for k in keys]
            except Exception:
                stop(label, len(keys), f"层键不是整数键: {keys}")
            if len(set(keys)) != 4 or len(set(layer_nums)) != 4:
                stop(label, len(keys), f"层键重复: {keys}")
            width = None
            for key in keys:
                arr = z[key]
                if arr.ndim != 2 or arr.shape[0] != 36:
                    rows = arr.shape[0] if arr.ndim >= 1 else 0
                    stop(label, rows, f"层{key}形状异常: {arr.shape}")
                if not np.issubdtype(arr.dtype, np.floating):
                    stop(label, arr.shape[0], f"层{key}类型不是浮点: {arr.dtype}")
                if width is None:
                    width = arr.shape[1]
                elif arr.shape[1] != width:
                    stop(label, arr.shape[1], f"层宽不一致: {arr.shape}")
            if width is None or width <= 0:
                stop(label, 0, "层宽异常")
    except AnomalyStop:
        raise
    except Exception as exc:
        stop(label, 0, f"NPZ读取失败: {type(exc).__name__}: {exc}")
    guard.check(label, 36)
    ordered = sorted(keys, key=lambda k: int(k))
    return ordered, width


def load_layer_features(model, layers, width, layer, guard, kinds):
    arrays = {}
    if "body" in kinds:
        arrays["body"] = np.empty((N, width), dtype=np.float64)
    if "all" in kinds:
        arrays["all"] = np.empty((N, 8 * width), dtype=np.float64)
    if "delta" in kinds:
        arrays["delta"] = np.empty((N, 4 * width), dtype=np.float64)

    expected_keys = set(layers)
    for b in range(BATCHES):
        fname = f"{b:03d}.npz"
        label = f"{model}/{fname}"
        guard.check(label, 36)
        try:
            with np.load(ROOT / model / fname, allow_pickle=False) as z:
                actual_keys = set(z.files)
                if actual_keys != expected_keys:
                    stop(
                        label,
                        len(z.files),
                        f"层键集合异常: {sorted(z.files)} != {layers}",
                    )
                arr = z[layer]
                if arr.ndim != 2 or arr.shape != (36, width):
                    rows = arr.shape[0] if arr.ndim >= 1 else 0
                    stop(
                        label,
                        rows,
                        f"层{layer}形状异常: {arr.shape}, 期望=(36,{width})",
                    )
                if not np.issubdtype(arr.dtype, np.floating):
                    stop(label, arr.shape[0], f"层{layer}类型不是浮点: {arr.dtype}")
                mat = np.asarray(arr, dtype=np.float64)
                finite = np.isfinite(mat)
                if not bool(finite.all()):
                    bad = int((~finite).sum())
                    stop(label, bad, f"层{layer}含非有限值: 个数={bad}")
                for seg in range(SEGMENTS_PER_BATCH):
                    base = 9 * seg
                    row_idx = b * SEGMENTS_PER_BATCH + seg
                    if "body" in arrays:
                        arrays["body"][row_idx] = mat[base]
                    if ("all" in arrays) or ("delta" in arrays):
                        qmat = mat[base + 1 : base + 9]
                        if "all" in arrays:
                            arrays["all"][row_idx] = qmat.reshape(-1)
                        if "delta" in arrays:
                            for p in range(4):
                                arrays["delta"][row_idx, p * width : (p + 1) * width] = (
                                    qmat[2 * p] - qmat[2 * p + 1]
                                )
        except AnomalyStop:
            raise
        except Exception as exc:
            stop(label, 0, f"NPZ读取失败: {type(exc).__name__}: {exc}")
        guard.check(label, 36)
    return arrays


def compute_readings(feature_matrix, labels, guard, context):
    fmat = np.asarray(feature_matrix, dtype=np.float64)
    if fmat.ndim != 2 or fmat.shape[0] != N:
        rows = fmat.shape[0] if fmat.ndim >= 1 else 0
        stop(context, rows, f"特征矩阵形状异常: {fmat.shape}")
    if not np.isfinite(fmat).all():
        bad = int((~np.isfinite(fmat)).sum())
        stop(context, bad, f"特征矩阵含非有限值: 个数={bad}")
    guard.check(context, N)

    train_mean = fmat[:TRAIN_N].mean(axis=0)
    centered_all = fmat - train_mean
    centered_train = centered_all[:TRAIN_N]
    train_labels = labels[:TRAIN_N]

    mean_scores = np.zeros((N, 6), dtype=np.float64)
    for j in range(6):
        col = train_labels[:, j]
        pos = col == 1
        neg = col == -1
        if not bool(pos.any()) or not bool(neg.any()):
            stop(context, TRAIN_N, f"第{j}列训练标签缺少正类或负类")
        w = centered_train[pos].mean(axis=0) - centered_train[neg].mean(axis=0)
        denom = float(w @ w)
        if not math.isfinite(denom):
            stop(context, TRAIN_N, f"第{j}列均值差平方长度非有限")
        if denom <= MEAN_NORM2_TOL:
            mean_scores[:, j] = 0.0
        else:
            mean_scores[:, j] = (centered_all @ w) / denom
    guard.check(context, N)

    K = centered_train @ centered_train.T
    evals, evecs = np.linalg.eigh(K)
    max_eval = float(evals[-1])
    if max_eval > 0.0:
        keep = evals > (max_eval * LS_RTOL)
    else:
        keep = np.zeros(evals.shape, dtype=bool)
    rank = int(np.count_nonzero(keep))
    if rank == 0:
        ls_scores = np.zeros((N, 6), dtype=np.float64)
    else:
        Q = evecs[:, keep]
        inv_vals = 1.0 / evals[keep]
        k_pinv = (Q * inv_vals) @ Q.T
        ls_scores = (
            (centered_all @ centered_train.T) @ k_pinv @ train_labels.astype(np.float64)
        )
    guard.check(context, N)

    for name, matrix in (("mean", mean_scores), ("ls", ls_scores)):
        if matrix.shape != (N, 6):
            stop(context, N, f"{name}输出形状异常: {matrix.shape}")
        if not np.isfinite(matrix).all():
            bad = int((~np.isfinite(matrix)).sum())
            stop(context, bad, f"{name}输出含非有限值: 个数={bad}")
    return {"mean": mean_scores, "ls": ls_scores, "rank": rank}


def serialize_entry(raw):
    return {
        "mean": raw["mean"].tolist(),
        "ls": raw["ls"].tolist(),
        "rank": int(raw["rank"]),
    }


def parse_trial_feature(feature):
    if feature in ("score8", "score4"):
        return feature, None
    if "." in feature:
        kind, layer = feature.split(".", 1)
        if kind in ("body", "all", "delta") and layer:
            return kind, layer
    stop("--trial", 1, f"特征名无效: {feature}")


def process_model(model, labels, input_ids, guard, only_feature=None):
    if only_feature in ("score8", "score4"):
        scores8 = load_scores(model, input_ids, guard)
        if only_feature == "score8":
            raw = compute_readings(scores8, labels, guard, f"{model}/score8")
            del scores8
            return {only_feature: serialize_entry(raw)}
        scores4 = make_score4(scores8)
        raw = compute_readings(scores4, labels, guard, f"{model}/score4")
        del scores8, scores4
        return {only_feature: serialize_entry(raw)}

    layers, width = get_layer_keys(model, guard)
    if only_feature is not None:
        kind, layer = parse_trial_feature(only_feature)
        if layer not in layers:
            stop(f"{model}/{only_feature}", 1, f"层键不存在: 可用层键={layers}")
        arrs = load_layer_features(model, layers, width, layer, guard, (kind,))
        fmat = arrs[kind]
        raw = compute_readings(fmat, labels, guard, f"{model}/{only_feature}")
        del arrs, fmat
        return {only_feature: serialize_entry(raw)}

    results = {}
    scores8 = load_scores(model, input_ids, guard)
    scores4 = make_score4(scores8)
    raw = compute_readings(scores8, labels, guard, f"{model}/score8")
    results["score8"] = serialize_entry(raw)
    del raw, scores8
    raw = compute_readings(scores4, labels, guard, f"{model}/score4")
    results["score4"] = serialize_entry(raw)
    del raw, scores4
    guard.check(f"{model}/score", N)

    for layer in layers:
        arrs = load_layer_features(
            model, layers, width, layer, guard, ("body", "all", "delta")
        )
        for kind in ("body", "all", "delta"):
            feature_name = f"{kind}.{layer}"
            raw = compute_readings(
                arrs[kind], labels, guard, f"{model}/{feature_name}"
            )
            results[feature_name] = serialize_entry(raw)
            arrs[kind] = None
            del raw
            guard.check(f"{model}/{feature_name}", N)
        del arrs
        gc.collect()
        guard.check(f"{model}/layer.{layer}", N)
    return results


def format_stats(entry):
    m = np.asarray(entry["mean"], dtype=np.float64)
    l = np.asarray(entry["ls"], dtype=np.float64)
    return (
        f"mean_shape={m.shape}, ls_shape={l.shape}, rank={entry['rank']}, "
        f"mean_range=({m.min():.6g},{m.max():.6g}), ls_range=({l.min():.6g},{l.max():.6g}), "
        f"mean_finite={bool(np.isfinite(m).all())}, ls_finite={bool(np.isfinite(l).all())}"
    )


def main():
    args = sys.argv[1:]
    trial = False
    trial_model = None
    trial_feature = None
    if len(args) == 0:
        pass
    elif len(args) == 3 and args[0] == "--trial":
        trial = True
        trial_model, trial_feature = args[1], args[2]
        if trial_model not in MODELS:
            stop("--trial", 1, f"模型名无效: {trial_model}")
        parse_trial_feature(trial_feature)
    else:
        stop("project.py", len(args), f"参数异常: {args!r}")

    guard = ResourceGuard()
    guard.check("startup", 0)
    labels, input_ids = load_inputs_and_labels(guard)

    if trial:
        validate_model_dir(trial_model)
        model_result = process_model(
            trial_model, labels, input_ids, guard, only_feature=trial_feature
        )
        entry = model_result[trial_feature]
        print(
            f"单特征小试: model={trial_model}; feature={trial_feature}; "
            f"{format_stats(entry)}"
        )
        print(
            f"小试完成: 行数={N}; 标签列数=6; 读数有限=true; "
            f"peak_rss_mib={guard.peak_rss / 1048576:.3f}; "
            f"min_available_mib={guard.min_avail / 1048576:.3f}; 未写文件"
        )
        return

    for model in MODELS:
        validate_model_dir(model)

    all_results = {}
    for model in MODELS:
        model_result = process_model(model, labels, input_ids, guard)
        all_results[model] = model_result
        gc.collect()
        guard.check(f"{model}/complete", N)

    output = {"labels": labels.tolist(), "models": all_results}
    guard.check("project.json", N)
    try:
        with (ROOT / "project.json").open("w", encoding="utf-8") as h:
            json.dump(output, h, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            h.write("\n")
    except Exception as exc:
        stop("project.json", 0, f"结果写出失败: {type(exc).__name__}: {exc}")
    guard.check("project.json", N)

    print(
        f"文件与条数: inputs.json=1段={len(input_ids)}; "
        + "; ".join(f"{m}:json=32,npz=32" for m in MODELS)
        + f"; 每批answers=32; 训练条数={TRAIN_N}; 标签组合={len({tuple(int(v) for v in labels[i]) for i in range(TRAIN_N)})}"
    )
    print(
        f"输出: labels=128x6; 每模型特征数=14(score8,score4,body.L,all.L,delta.L各层); "
        f"每特征读数=128x6x2方法; 异常=无; "
        f"peak_rss_mib={guard.peak_rss / 1048576:.3f}; "
        f"min_available_mib={guard.min_avail / 1048576:.3f}; "
        f"已写project.json"
    )


if __name__ == "__main__":
    try:
        main()
    except AnomalyStop as exc:
        print(f"异常停止: 文件={exc.file_label}; 条数={exc.count}; 异常={exc.anomaly}", file=sys.stderr)
        sys.exit(2)
