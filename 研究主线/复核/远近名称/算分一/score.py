import os
import sys

# 必须在导入 numpy 前限制为单线程
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import json
import math
import re

import numpy as np
import psutil


MIB = 1024 * 1024
MIN_AVAILABLE_BYTES = 2200 * MIB
MAX_PEAK_BYTES = 480 * MIB
EXPECTED_CASE_BATCHES = [f"{i:03d}" for i in range(37)]
TARGET_MONTHS = ["2024-04", "2024-05"]
EXPECTED_OLD_TOTAL = 19
EXPECTED_TOTAL_ROWS = 1318

CWD = os.path.abspath(os.getcwd())
PROCESS = psutil.Process()
PEAK_OBSERVED = 0


def check_memory(stage):
    global PEAK_OBSERVED
    vm = psutil.virtual_memory()
    if vm.available < MIN_AVAILABLE_BYTES:
        raise RuntimeError(
            f"物理可用内存不足 2200 MiB（当前 {vm.available / MIB:.1f} MiB，阶段 {stage}）"
        )
    mi = PROCESS.memory_info()
    rss = int(mi.rss)
    peak_wset = int(getattr(mi, "peak_wset", 0) or 0)
    PEAK_OBSERVED = max(PEAK_OBSERVED, rss, peak_wset)
    if PEAK_OBSERVED > MAX_PEAK_BYTES:
        raise RuntimeError(
            f"进程峰值超过 480 MiB（当前 {PEAK_OBSERVED / MIB:.1f} MiB，阶段 {stage}）"
        )


def safe_path(*parts):
    for part in parts:
        if (
            not isinstance(part, str)
            or not part
            or part in (".", "..")
            or "/" in part
            or "\\" in part
        ):
            raise ValueError(f"非法路径片段: {part!r}")
    path = os.path.abspath(os.path.join(CWD, *parts))
    if os.path.normcase(os.path.commonpath([CWD, path])) != os.path.normcase(CWD):
        raise ValueError(f"路径越出当前目录: {path}")
    return path


def load_json(path, label):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"缺少输入文件: {label}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def parse_models(args):
    if not args:
        raise ValueError("缺少模型名参数")
    if len(set(args)) != len(args):
        raise ValueError("模型名参数重复")
    models = []
    for model in args:
        if (
            not isinstance(model, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model)
            or ".." in model
        ):
            raise ValueError(f"非法模型名: {model!r}")
        models.append(model)
    return models


def validate_layers(raw, label):
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{label} layers 缺失或为空")
    if not all(is_int(x) and x >= 0 for x in raw):
        raise ValueError(f"{label} layers 必须为非负整数")
    if len(set(raw)) != len(raw):
        raise ValueError(f"{label} layers 存在重复")
    return list(raw)


def parse_groups(groups):
    if not isinstance(groups, dict):
        raise ValueError("groups.json 顶层不是对象")
    for key in ("classes", "months", "index"):
        if key not in groups:
            raise ValueError(f"groups.json 缺少键: {key}")

    classes = groups["classes"]
    if (
        not isinstance(classes, list)
        or len(classes) != 4
        or not all(isinstance(c, str) and c for c in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("groups.json classes 不一致")
    class_index = {name: i for i, name in enumerate(classes)}

    index = groups["index"]
    months = groups["months"]
    if not isinstance(index, dict) or not isinstance(months, dict):
        raise ValueError("groups.json index/months 格式不一致")

    old_batch_for_month = {}
    for month in TARGET_MONTHS:
        if month not in months:
            raise ValueError(f"groups.json 缺少月份 {month}")
        matches = []
        for batch, meta in index.items():
            if (
                isinstance(meta, list)
                and len(meta) >= 2
                and meta[0] == month
                and meta[1] == "B"
            ):
                matches.append(batch)
        if len(matches) != 1:
            raise ValueError(f"groups.json 中 {month} 的 B 版索引不唯一或缺失")
        batch = matches[0]
        if not isinstance(batch, str) or not re.fullmatch(r"\d{3}", batch):
            raise ValueError(f"groups.json 批号格式不一致: {batch!r}")
        old_batch_for_month[month] = batch

    month_specs = {}
    total_children = 0
    for month in TARGET_MONTHS:
        md = months[month]
        if not isinstance(md, dict) or not isinstance(md.get("groups"), list):
            raise ValueError(f"groups.json 月份 {month} 的 groups 格式不一致")
        groups_list = md["groups"]
        parent_ids = set()
        child_ids = set()
        child_specs = []
        for gi, group in enumerate(groups_list):
            if not isinstance(group, dict):
                raise ValueError(f"{month} 第 {gi + 1} 组格式不一致")
            parent = group.get("parent")
            children = group.get("children")
            if (
                not isinstance(parent, dict)
                or not isinstance(children, list)
                or not children
            ):
                raise ValueError(f"{month} 第 {gi + 1} 组 parent/children 缺失")
            parent_id = parent.get("id")
            parent_name = parent.get("name")
            if not is_int(parent_id) or parent_name not in class_index:
                raise ValueError(f"{month} 第 {gi + 1} 组 parent 类别不一致")
            if parent_id in parent_ids:
                raise ValueError(f"{month} 组 parent id 重复: {parent_id}")
            parent_ids.add(parent_id)
            class_idx = class_index[parent_name]
            for ci, child in enumerate(children):
                if not isinstance(child, dict):
                    raise ValueError(f"{month} 第 {gi + 1} 组第 {ci + 1} 子项格式不一致")
                child_id = child.get("id")
                child_name = child.get("name")
                if not is_int(child_id) or not isinstance(child_name, str):
                    raise ValueError(f"{month} 第 {gi + 1} 组第 {ci + 1} 子项 id/name 不一致")
                if child_id in child_ids:
                    raise ValueError(f"{month} 子项 id 重复: {child_id}")
                child_ids.add(child_id)
                child_specs.append(
                    {
                        "id": child_id,
                        "name": child_name,
                        "class_idx": class_idx,
                        "group_index": gi,
                    }
                )
        if parent_ids & child_ids:
            raise ValueError(f"{month} parent id 与 child id 冲突")
        nested = md.get("nested")
        if nested is not None and (not is_int(nested) or nested != len(child_specs)):
            raise ValueError(f"{month} nested 与子项数不一致")
        month_specs[month] = {
            "batch": old_batch_for_month[month],
            "parent_ids": parent_ids,
            "child_ids": child_ids,
            "child_specs": child_specs,
        }
        total_children += len(child_specs)

    if total_children != EXPECTED_OLD_TOTAL:
        raise ValueError(
            f"2024-04/2024-05 子项总数应为 {EXPECTED_OLD_TOTAL}，实际 {total_children}"
        )
    if len(set(old_batch_for_month.values())) != len(TARGET_MONTHS):
        raise ValueError("2024-04 与 2024-05 的 B 版批号重复")
    return classes, class_index, month_specs, old_batch_for_month


def parse_cases(cases):
    if not isinstance(cases, dict):
        raise ValueError("cases.json 顶层不是对象")
    if sorted(cases.keys()) != EXPECTED_CASE_BATCHES:
        raise ValueError("cases.json 批号必须恰好为 000 到 036")
    total_rows = 0
    for batch in EXPECTED_CASE_BATCHES:
        rows = cases[batch]
        if not isinstance(rows, list):
            raise ValueError(f"cases.json[{batch}] 不是列表")
        for idx, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != 7:
                raise ValueError(f"cases.json[{batch}] 第 {idx + 1} 行格式不一致")
            text = row[4]
            start = row[5]
            end = row[6]
            if (
                not isinstance(text, str)
                or not is_int(start)
                or not is_int(end)
                or start < 0
                or end < start
                or end > len(text)
            ):
                raise ValueError(f"cases.json[{batch}] 第 {idx + 1} 行文本位置不一致")
        total_rows += len(rows)
    if total_rows != EXPECTED_TOTAL_ROWS:
        raise ValueError(f"cases.json 总行数应为 {EXPECTED_TOTAL_ROWS}，实际 {total_rows}")
    return EXPECTED_CASE_BATCHES, total_rows


def normalize_rows(matrix):
    norms = np.sqrt(np.sum(matrix * matrix, axis=1, dtype=np.float64))
    out = np.zeros_like(matrix, dtype=np.float64)
    nonzero = norms > 0.0
    out[nonzero] = matrix[nonzero] / norms[nonzero, None]
    return out


def load_old_month(model, month_spec, month_label):
    batch = month_spec["batch"]
    json_path = safe_path("old", model, f"{batch}.json")
    npz_path = safe_path("old", model, f"{batch}.npz")
    obj = load_json(json_path, f"old/{model}/{batch}.json")
    if not isinstance(obj, dict):
        raise ValueError(f"old/{model}/{batch}.json 顶层不是对象")
    if obj.get("key") != model:
        raise ValueError(f"old/{model}/{batch}.json key 不一致: {obj.get('key')!r}")
    if obj.get("g") != batch:
        raise ValueError(f"old/{model}/{batch}.json 批号不一致: {obj.get('g')!r}")
    layers = validate_layers(obj.get("layers"), f"old/{model}/{batch}.json")

    refs = obj.get("refs")
    obs = obj.get("obs")
    ids = obj.get("ids")
    lp = obj.get("lp")
    if not isinstance(obs, list) or not obs or not all(is_int(x) for x in obs):
        raise ValueError(f"old/{model}/{batch}.json obs 格式不一致")
    if len(set(obs)) != len(obs):
        raise ValueError(f"old/{model}/{batch}.json obs 行号重复")
    obs_map = {pos: row for row, pos in enumerate(obs)}
    if not isinstance(ids, list) or len(ids) != len(obs):
        raise ValueError(f"old/{model}/{batch}.json ids 长度不一致")
    if not isinstance(lp, list) or len(lp) != len(obs):
        raise ValueError(f"old/{model}/{batch}.json lp 长度不一致")
    if not isinstance(refs, list):
        raise ValueError(f"old/{model}/{batch}.json refs 格式不一致")

    parent_ids = month_spec["parent_ids"]
    child_ids = month_spec["child_ids"]
    child_refs = {}
    covered_positions = []
    for ri, ref in enumerate(refs):
        if (
            not isinstance(ref, list)
            or len(ref) != 7
            or not all(is_int(x) for x in ref)
        ):
            raise ValueError(f"old/{model}/{batch}.json 第 {ri + 1} 行 ref 格式不一致")
        segment_id = ref[0]
        left = ref[3]
        right = ref[4]
        if left < 0 or right <= left:
            raise ValueError(f"old/{model}/{batch}.json 第 {ri + 1} 行词位范围不一致")
        if segment_id in parent_ids:
            pass
        elif segment_id in child_ids:
            if segment_id in child_refs:
                raise ValueError(
                    f"old/{model}/{batch}.json 子项 {segment_id} ref 重复"
                )
            child_refs[segment_id] = ref
        else:
            raise ValueError(
                f"old/{model}/{batch}.json 含未知段号 {segment_id}"
            )
        for pos in range(left, right):
            if pos not in obs_map:
                raise ValueError(
                    f"old/{model}/{batch}.json 段号 {segment_id} 词位 {pos} 不在 obs 中"
                )
            covered_positions.append(pos)
    if (
        len(covered_positions) != len(obs)
        or len(set(covered_positions)) != len(obs)
        or set(covered_positions) != set(obs)
    ):
        raise ValueError(f"old/{model}/{batch}.json refs 与 obs 不一致")

    row_indices = []
    train_classes = []
    for spec in month_spec["child_specs"]:
        child_id = spec["id"]
        if child_id not in child_refs:
            raise ValueError(
                f"old/{model}/{batch}.json 缺少子项 {child_id} 的 ref"
            )
        ref = child_refs[child_id]
        left = ref[3]
        right = ref[4]
        row_indices.append([obs_map[pos] for pos in range(left, right)])
        train_classes.append(spec["class_idx"])

    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"缺少输入文件: old/{model}/{batch}.npz")
    means_by_layer = {}
    with np.load(npz_path, allow_pickle=False) as npz:
        available = set(npz.files)
        for layer in layers:
            key = str(layer)
            if key not in available:
                raise ValueError(f"old/{model}/{batch}.npz 缺少层 {key}")
            arr = np.asarray(npz[key], dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != len(obs) or arr.shape[1] <= 0:
                raise ValueError(
                    f"old/{model}/{batch}.npz 层 {key} 形状不一致: {arr.shape}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"old/{model}/{batch}.npz 层 {key} 含非有限值")
            item_means = []
            for rows in row_indices:
                item_means.append(
                    np.mean(arr[rows, :], axis=0, dtype=np.float64)
                )
            means_by_layer[layer] = item_means
    if len(train_classes) != len(month_spec["child_specs"]):
        raise ValueError("旧训练项数量不一致")
    return layers, means_by_layer, train_classes


def build_old_for_model(model, classes, month_specs):
    old_layers = None
    train_classes = []
    all_means = None
    for month in TARGET_MONTHS:
        layers, means_by_layer, month_classes = load_old_month(
            model, month_specs[month], month
        )
        check_memory(f"old {model} {month}")
        if old_layers is None:
            old_layers = layers
            all_means = {layer: [] for layer in old_layers}
        elif set(layers) != set(old_layers):
            raise ValueError(f"old/{model} 两个旧批次的层集合不一致")
        for layer in old_layers:
            if layer not in means_by_layer:
                raise ValueError(f"old/{model} 缺少层 {layer} 的旧向量")
            all_means[layer].extend(means_by_layer[layer])
        train_classes.extend(month_classes)

    if old_layers is None or all_means is None:
        raise ValueError(f"old/{model} 缺少旧训练数据")
    if len(train_classes) != EXPECTED_OLD_TOTAL:
        raise ValueError(
            f"old/{model} 训练项数应为 {EXPECTED_OLD_TOTAL}，实际 {len(train_classes)}"
        )
    counts = [0] * len(classes)
    for idx in train_classes:
        if not (0 <= idx < len(classes)):
            raise ValueError(f"old/{model} 类别序号越界: {idx}")
        counts[idx] += 1
    if any(c == 0 for c in counts):
        raise ValueError(f"old/{model} 存在没有旧向量的类别")

    stats = {}
    dimension = None
    for layer in old_layers:
        vectors = all_means[layer]
        if len(vectors) != EXPECTED_OLD_TOTAL:
            raise ValueError(f"old/{model} 层 {layer} 旧向量数不一致")
        stack = np.stack(vectors, axis=0)
        if stack.ndim != 2 or stack.shape[1] <= 0:
            raise ValueError(f"old/{model} 层 {layer} 向量形状不一致")
        if dimension is None:
            dimension = stack.shape[1]
        elif stack.shape[1] != dimension:
            raise ValueError(f"old/{model} 各层向量维度不一致")
        if not np.isfinite(stack).all():
            raise ValueError(f"old/{model} 层 {layer} 旧向量含非有限值")
        mean = np.mean(stack, axis=0, dtype=np.float64)
        unit = normalize_rows(stack - mean)
        stats[layer] = {"mean": mean, "unit": unit}
    return old_layers, stats, train_classes


def process_new_for_model(
    model, batch_keys, cases, classes, old_stats, train_classes
):
    train_array = np.asarray(train_classes, dtype=np.int64)
    class_columns = {}
    for class_idx in range(len(classes)):
        columns = np.where(train_array == class_idx)[0]
        if len(columns) == 0:
            raise ValueError(f"{model} 类别 {class_idx} 没有旧向量")
        class_columns[class_idx] = columns

    result_batches = {}
    total_rows = 0
    for batch in batch_keys:
        check_memory(f"{model} batch {batch} start")
        json_path = safe_path("new", model, f"{batch}.json")
        npz_path = safe_path("new", model, f"{batch}.npz")
        obj = load_json(json_path, f"new/{model}/{batch}.json")
        if not isinstance(obj, dict):
            raise ValueError(f"new/{model}/{batch}.json 顶层不是对象")
        if obj.get("key") != model:
            raise ValueError(
                f"new/{model}/{batch}.json key 不一致: {obj.get('key')!r}"
            )
        if obj.get("g") != batch:
            raise ValueError(
                f"new/{model}/{batch}.json 批号不一致: {obj.get('g')!r}"
            )
        layers = validate_layers(obj.get("layers"), f"new/{model}/{batch}.json")
        for layer in layers:
            if layer not in old_stats:
                raise ValueError(
                    f"new/{model}/{batch}.json 层 {layer} 在旧数据中不存在"
                )

        case_rows = cases[batch]
        refs = obj.get("refs")
        obs = obj.get("obs")
        ids = obj.get("ids")
        lp_raw = obj.get("lp")
        if not isinstance(refs, list) or len(refs) != len(case_rows):
            raise ValueError(f"new/{model}/{batch}.json refs 行数与 cases 不一致")
        if (
            not isinstance(obs, list)
            or not isinstance(ids, list)
            or not isinstance(lp_raw, list)
        ):
            raise ValueError(f"new/{model}/{batch}.json obs/ids/lp 格式不一致")
        nrows = len(lp_raw)
        if nrows <= 0 or len(obs) != nrows or len(ids) != nrows:
            raise ValueError(f"new/{model}/{batch}.json 元数据长度不一致")
        lp_array = np.asarray(lp_raw, dtype=np.float64)
        if (
            lp_array.ndim != 1
            or lp_array.shape[0] != nrows
            or not np.isfinite(lp_array).all()
        ):
            raise ValueError(f"new/{model}/{batch}.json lp 数值不一致")

        slices = []
        previous_end = 0
        for idx, ref in enumerate(refs):
            if (
                not isinstance(ref, list)
                or len(ref) != 4
                or not all(is_int(x) for x in ref)
            ):
                raise ValueError(
                    f"new/{model}/{batch}.json 第 {idx + 1} 行 ref 格式不一致"
                )
            left, right, start, end = ref
            if left < 0 or right <= left:
                raise ValueError(
                    f"new/{model}/{batch}.json 第 {idx + 1} 行词位范围不一致"
                )
            if start < 0 or end <= start or end > nrows:
                raise ValueError(
                    f"new/{model}/{batch}.json 第 {idx + 1} 行切片越界"
                )
            if right - left != end - start:
                raise ValueError(
                    f"new/{model}/{batch}.json 第 {idx + 1} 行 token 个数不一致: "
                    f"{right - left} != {end - start}"
                )
            if start != previous_end:
                raise ValueError(
                    f"new/{model}/{batch}.json 第 {idx + 1} 行切片不连续"
                )
            previous_end = end
            slices.append((start, end))
        if previous_end != nrows:
            raise ValueError(f"new/{model}/{batch}.json 切片未覆盖全部行")

        new_means = {}
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"缺少输入文件: new/{model}/{batch}.npz")
        with np.load(npz_path, allow_pickle=False) as npz:
            available = set(npz.files)
            for layer in layers:
                key = str(layer)
                if key not in available:
                    raise ValueError(f"new/{model}/{batch}.npz 缺少层 {key}")
                arr = np.asarray(npz[key], dtype=np.float64)
                expected_dim = old_stats[layer]["unit"].shape[1]
                if (
                    arr.ndim != 2
                    or arr.shape[0] != nrows
                    or arr.shape[1] != expected_dim
                ):
                    raise ValueError(
                        f"new/{model}/{batch}.npz 层 {key} 形状不一致: {arr.shape}"
                    )
                if not np.isfinite(arr).all():
                    raise ValueError(f"new/{model}/{batch}.npz 层 {key} 含非有限值")
                means = np.empty(
                    (len(slices), expected_dim), dtype=np.float64
                )
                for i, (start, end) in enumerate(slices):
                    means[i] = np.mean(
                        arr[start:end, :], axis=0, dtype=np.float64
                    )
                new_means[layer] = means

        nll = []
        for start, end in slices:
            value = -float(np.mean(lp_array[start:end], dtype=np.float64))
            if not math.isfinite(value):
                raise ValueError(f"new/{model}/{batch}.json nll 非有限值")
            nll.append(value)

        scores_by_layer = {}
        for layer in layers:
            stats = old_stats[layer]
            centered = new_means[layer] - stats["mean"]
            new_unit = normalize_rows(centered)
            dots = np.dot(new_unit, stats["unit"].T)
            scores = np.empty((len(slices), len(classes)), dtype=np.float64)
            for class_idx in range(len(classes)):
                columns = class_columns[class_idx]
                scores[:, class_idx] = np.mean(
                    dots[:, columns], axis=1, dtype=np.float64
                )
            if not np.isfinite(scores).all():
                raise ValueError(f"new/{model}/{batch}.json 层 {layer} 得分非有限值")
            scores_by_layer[str(layer)] = scores.tolist()

        result_batches[batch] = {"scores": scores_by_layer, "nll": nll}
        total_rows += len(slices)
        check_memory(f"{model} batch {batch} end")

    if total_rows != EXPECTED_TOTAL_ROWS:
        raise ValueError(
            f"{model} 总行数应为 {EXPECTED_TOTAL_ROWS}，实际 {total_rows}"
        )
    result = {
        "labels": list(classes),
        "train": [int(x) for x in train_classes],
        "batches": result_batches,
    }
    return result, total_rows


def write_outputs(results):
    targets = []
    for model in results:
        path = safe_path(f"{model}.json")
        if os.path.lexists(path):
            raise FileExistsError(f"输出文件已存在，禁止覆盖: {model}.json")
        targets.append((model, path))
    for model, path in targets:
        check_memory(f"write {model}")
        with open(path, "x", encoding="utf-8") as f:
            json.dump(results[model], f, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        check_memory(f"written {model}")


def main(argv):
    check_memory("startup")
    models = parse_models(argv[1:])
    for model in models:
        output_path = safe_path(f"{model}.json")
        if os.path.lexists(output_path):
            raise FileExistsError(f"输出文件已存在，禁止覆盖: {model}.json")

    groups = load_json(safe_path("groups.json"), "groups.json")
    classes, _, month_specs, _ = parse_groups(groups)
    cases = load_json(safe_path("cases.json"), "cases.json")
    batch_keys, _ = parse_cases(cases)
    check_memory("input loaded")

    results = {}
    summaries = []
    for model in models:
        old_layers, old_stats, train_classes = build_old_for_model(
            model, classes, month_specs
        )
        check_memory(f"old {model} complete")
        result, total_rows = process_new_for_model(
            model, batch_keys, cases, classes, old_stats, train_classes
        )
        results[model] = result
        summaries.append((model, len(result["batches"]), total_rows))
        check_memory(f"{model} complete")

    write_outputs(results)
    for model, num_batches, total_rows in summaries:
        print(f"{model}: {num_batches} batches, {total_rows} rows -> {model}.json")
    return 0


if __name__ == "__main__":
    try:
        exit_code = main(sys.argv)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        exit_code = 1
    sys.exit(exit_code)
