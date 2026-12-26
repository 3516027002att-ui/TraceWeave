import json
import os
import sys
import time
from functools import cmp_to_key


INPUT_PATH = "units.json"
OUTPUT_PATH = "all.json"


def validate_units(data):
    if not isinstance(data, list):
        raise ValueError("units.json 顶层必须是列表")
    for row_index, row in enumerate(data):
        if not isinstance(row, list):
            raise ValueError(f"第 {row_index} 项不是数组")
        for value in row:
            if type(value) is not int:
                raise ValueError(f"第 {row_index} 项含非整数元素")


def raw_equal(left, right):
    if len(left) != len(right):
        return False
    for position in range(len(left)):
        if left[position] != right[position]:
            return False
    return True


def raw_compare(left, right):
    left_len = len(left)
    right_len = len(right)
    limit = left_len if left_len < right_len else right_len
    for position in range(limit):
        left_value = left[position]
        right_value = right[position]
        if left_value < right_value:
            return -1
        if left_value > right_value:
            return 1
    if left_len < right_len:
        return -1
    if left_len > right_len:
        return 1
    return 0


def build_index_groups(units):
    buckets = {}
    for row_index, row in enumerate(units):
        key = tuple(row)
        bucket = buckets.get(key)
        if bucket is None:
            buckets[key] = [row_index]
        else:
            bucket.append(row_index)
    return sorted(buckets.values(), key=lambda group: group[0])


def build_raw_groups(units):
    order = list(range(len(units)))

    def compare_indices(left_index, right_index):
        return raw_compare(units[left_index], units[right_index])

    order.sort(key=cmp_to_key(compare_indices))
    groups = []
    for row_index in order:
        if not groups or not raw_equal(units[row_index], units[groups[-1][0]]):
            groups.append([row_index])
        else:
            groups[-1].append(row_index)
    for group in groups:
        group.sort()
    groups.sort(key=lambda group: group[0])
    return groups


def verify_groups(units, index_groups, raw_groups):
    row_count = len(units)
    if index_groups != raw_groups:
        raise AssertionError("等值索引分组与原始逐元素排序分组不一致")

    covered = []
    for group in index_groups:
        if not group:
            raise AssertionError("出现空组")
        if group != sorted(group) or len(group) != len(set(group)):
            raise AssertionError("组内原始编号未严格升序")
        reference = units[group[0]]
        for row_index in group:
            if not raw_equal(reference, units[row_index]):
                raise AssertionError("组内存在逐元素不相等的项")
        covered.extend(group)

    if len(covered) != row_count or sorted(covered) != list(range(row_count)):
        raise AssertionError("输出未完整且唯一覆盖全部原始编号")

    first_items = [group[0] for group in index_groups]
    if first_items != sorted(first_items):
        raise AssertionError("组列表未按每组第一项升序")

    for position in range(1, len(raw_groups)):
        if raw_equal(units[raw_groups[position - 1][0]], units[raw_groups[position][0]]):
            raise AssertionError("原始排序分组边界出现相等项")


def write_exclusive(path, payload):
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o666)
    try:
        with os.fdopen(fd, "wb") as target:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
    except BaseException:
        raise


def main():
    started = time.perf_counter()
    exception_text = "无"
    row_count = 0
    group_count = 0
    repeated_group_count = 0
    max_multiplicity = 0
    try:
        with open(INPUT_PATH, "r", encoding="utf-8") as source:
            units = json.load(source)
        validate_units(units)
        row_count = len(units)

        index_groups = build_index_groups(units)
        raw_groups = build_raw_groups(units)
        verify_groups(units, index_groups, raw_groups)

        write_exclusive(OUTPUT_PATH, index_groups)

        group_count = len(index_groups)
        repeated_group_count = sum(1 for group in index_groups if len(group) >= 2)
        max_multiplicity = max((len(group) for group in index_groups), default=0)
    except Exception as error:
        exception_text = f"{type(error).__name__}: {error}"
        print(f"总行数: {row_count}")
        print(f"总组数: {group_count}")
        print(f"至少两条的组数: {repeated_group_count}")
        print(f"最大重数: {max_multiplicity}")
        print(f"秒数: {time.perf_counter() - started:.6f}")
        print(f"异常: {exception_text}")
        return 1

    print(f"总行数: {row_count}")
    print(f"总组数: {group_count}")
    print(f"至少两条的组数: {repeated_group_count}")
    print(f"最大重数: {max_multiplicity}")
    print(f"秒数: {time.perf_counter() - started:.6f}")
    print(f"异常: {exception_text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
