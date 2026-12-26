import itertools
import json
import math
import os


LABELS = (0, 1, 2, 3)
GROUP_NAMES = ("spot", "item", "month", "name", "pool")


def fail(message):
    raise RuntimeError(message)


def load_inputs():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ref_path = os.path.join(base_dir, "ref.json")
    names_path = os.path.join(base_dir, "names.json")

    with open(ref_path, "r", encoding="utf-8") as f:
        ref = json.load(f)
    with open(names_path, "r", encoding="utf-8") as f:
        names_data = json.load(f)

    if not isinstance(names_data, list) or len(names_data) != 38:
        fail("names.json 必须包含38行")
    if not isinstance(ref, dict) or len(ref) != 4:
        fail("ref.json 必须包含4款模型")

    mj_to_name = {}
    for entry in names_data:
        if not isinstance(entry, list) or len(entry) != 3:
            fail("names.json 行格式错误")
        m, j, name = entry
        if not isinstance(m, str):
            fail("names.json 月份格式错误")
        if not isinstance(j, int) or isinstance(j, bool):
            fail("names.json 段号格式错误")
        if not isinstance(name, str):
            fail("names.json 品名格式错误")
        key = (m, j)
        if key in mj_to_name:
            fail("names.json 存在重复的 [m,j]")
        mj_to_name[key] = name.lower()

    return ref, mj_to_name


def validate_raw(raw, mj_to_name, context):
    if not isinstance(raw, list) or len(raw) != 456:
        fail(f"{context}: raw 必须包含456行")

    rows_by_mj = {}
    rows_by_spot = {}
    seen_mj = set()

    for index, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != 5:
            fail(f"{context}: 第{index}行格式错误")
        m, j, r, label, d = row
        if not isinstance(m, str) or not isinstance(r, str):
            fail(f"{context}: 第{index}行月份或早文格式错误")
        if not isinstance(j, int) or isinstance(j, bool):
            fail(f"{context}: 第{index}行段号格式错误")
        if not isinstance(label, int) or isinstance(label, bool) or label not in LABELS:
            fail(f"{context}: 第{index}行标签格式错误")
        if not isinstance(d, list) or len(d) != 4:
            fail(f"{context}: 第{index}行 d 长度错误")
        for value in d:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                fail(f"{context}: 第{index}行 d 数值格式错误")
        if (m, j) not in mj_to_name:
            fail(f"{context}: 第{index}行 [m,j] 不在 names.json 中")

        seen_mj.add((m, j))
        rows_by_mj.setdefault((m, j), []).append(index)
        rows_by_spot.setdefault((m, j, r), []).append(index)

    if seen_mj != set(mj_to_name):
        fail(f"{context}: raw 与 names.json 的 [m,j] 集合不一致")
    for (m, j), indices in rows_by_mj.items():
        if len(indices) != 12:
            fail(f"{context}: [{m},{j}] 缺少行")
    for key, indices in rows_by_spot.items():
        if len(indices) != 4:
            fail(f"{context}: {key} 缺少标签行")
        labels = sorted(raw[index][3] for index in indices)
        if labels != list(LABELS):
            fail(f"{context}: {key} 标签不完整")

    return rows_by_mj


def build_edges(raw, indices, context):
    if {raw[index][3] for index in indices} != set(LABELS):
        fail(f"{context}: 分组标签不完整")

    edges = {}
    for index in indices:
        row = raw[index]
        label = row[3]
        d = row[4]
        for other in LABELS:
            if other == label:
                continue
            weight = d[other] - d[label]
            edge = (label, other)
            if edge not in edges or weight < edges[edge][0]:
                edges[edge] = (weight, index)

    for source in LABELS:
        for target in LABELS:
            if source != target and (source, target) not in edges:
                fail(f"{context}: 缺少边 {source}->{target}")
    return edges


def best_cycle(edges, length, context):
    best = None
    for subset in itertools.combinations(LABELS, length):
        start = subset[0]
        for rest in itertools.permutations(subset[1:]):
            sequence = (start,) + rest
            total = 0.0
            row_ids = []
            for position in range(length):
                source = sequence[position]
                target = sequence[(position + 1) % length]
                weight, row_index = edges[(source, target)]
                total += weight
                row_ids.append(row_index)
            average = total / length
            if (
                best is None
                or average < best[0]
                or (average == best[0] and sequence < best[1])
            ):
                best = (average, sequence, row_ids)

    if best is None:
        fail(f"{context}: 长度{length}无可用回路")
    return [best[0], list(best[1]), best[2]]


def compute_layer(raw, mj_to_name, context):
    rows_by_mj = validate_raw(raw, mj_to_name, context)

    grouped = {group_name: {} for group_name in GROUP_NAMES}
    for index, row in enumerate(raw):
        m, j, r, label, d = row
        lowercase_name = mj_to_name[(m, j)]
        keys = {
            "spot": (m, j, r),
            "item": (m, j),
            "month": (m,),
            "name": (lowercase_name,),
            "pool": (),
        }
        for group_name, key in keys.items():
            grouped[group_name].setdefault(key, []).append(index)

    expected_keys = {
        "spot": set(
            (row[0], row[1], row[2]) for row in raw
        ),
        "item": set(mj_to_name.keys()),
        "month": {(m,) for m, _ in mj_to_name},
        "name": {(name,) for name in mj_to_name.values()},
        "pool": {()},
    }
    for group_name in GROUP_NAMES:
        if set(grouped[group_name]) != expected_keys[group_name]:
            fail(f"{context}: {group_name} 分组键不完整")

    layer_result = {}
    for group_name in GROUP_NAMES:
        rows = []
        for key in sorted(grouped[group_name]):
            indices = grouped[group_name][key]
            group_context = f"{context}/{group_name}/{key}"
            edges = build_edges(raw, indices, group_context)
            result2 = best_cycle(edges, 2, group_context)
            result3 = best_cycle(edges, 3, group_context)
            result4 = best_cycle(edges, 4, group_context)
            rows.append([list(key), result2, result3, result4])
        layer_result[group_name] = rows

    return layer_result


def main():
    ref, mj_to_name = load_inputs()
    result = {}

    for model, layers in ref.items():
        if not isinstance(layers, dict) or len(layers) != 4:
            fail(f"{model}: 必须包含4层")
        result[model] = {}
        for layer_name, layer_data in layers.items():
            if not isinstance(layer_data, dict) or "raw" not in layer_data:
                fail(f"{model}/{layer_name}: 缺少 raw")
            context = f"{model}/{layer_name}"
            result[model][layer_name] = compute_layer(
                layer_data["raw"], mj_to_name, context
            )

    if len(result) != 4:
        fail("模型结果不完整")
    for model, layers in result.items():
        if len(layers) != 4:
            fail(f"{model}: 层结果不完整")
        for layer_name, groups in layers.items():
            if set(groups) != set(GROUP_NAMES):
                fail(f"{model}/{layer_name}: 分组结果不完整")
            for group_name in GROUP_NAMES:
                if not groups[group_name]:
                    fail(f"{model}/{layer_name}/{group_name}: 结果为空")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, "cycles.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
