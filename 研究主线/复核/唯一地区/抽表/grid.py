#!/usr/bin/env python3
"""Reconstruct table rows, labels and cell word numbers from table.json."""

import bisect
import json
import math
import time


POS_TOL = 0.5
LINE_Y_TOL = 3.0
H_LINE_MAX_HEIGHT = 1.0
ROW_LABEL_LEFT_MAX = 65.0
ROW_LABEL_RIGHT_MIN = 70.0


def cluster_positions(values, tol=POS_TOL):
    vals = sorted(values)
    groups = []
    for val in vals:
        if not groups or val - groups[-1][-1] > tol:
            groups.append([val])
        else:
            groups[-1].append(val)
    return [sum(group) / len(group) for group in groups]


def box_center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def order_label_items(items):
    """Order label words top-to-bottom by line, then left-to-right."""
    items = sorted(items, key=lambda item: (item[3], item[2]))
    lines = []
    for item in items:
        cy = item[3]
        if not lines:
            lines.append([item])
            continue
        line_mean_cy = sum(x[3] for x in lines[-1]) / len(lines[-1])
        if cy - line_mean_cy > LINE_Y_TOL:
            lines.append([item])
        else:
            lines[-1].append(item)
    ordered = []
    for line in lines:
        line.sort(key=lambda item: item[2])
        ordered.extend(line)
    return ordered


def main():
    start = time.perf_counter()
    with open("table.json", "r", encoding="utf-8") as handle:
        data = json.load(handle)

    output_rows = []
    exceptions = []
    page_row_counts = {}
    total_word_count = 0
    total_cell_count = 0

    for page_key in sorted(data.keys(), key=lambda key: int(key)):
        page = int(page_key)
        page_data = data[page_key]
        words = page_data["words"]
        lines = page_data["lines"]

        # Horizontal label-column boundary lines: left < 65, right > 70, height < 1.
        horizontal_boundary_y = []
        for x0, y0, x1, y1 in lines:
            if abs(y1 - y0) < H_LINE_MAX_HEIGHT:
                left_x, right_x = (x0, x1) if x0 <= x1 else (x1, x0)
                if left_x < ROW_LABEL_LEFT_MAX and right_x > ROW_LABEL_RIGHT_MIN:
                    horizontal_boundary_y.append((y0 + y1) / 2.0)
        boundaries = cluster_positions(horizontal_boundary_y)

        # Vertical grid segments.
        vertical_segments = []
        for x0, y0, x1, y1 in lines:
            if abs(x1 - x0) < H_LINE_MAX_HEIGHT and abs(y1 - y0) > H_LINE_MAX_HEIGHT:
                x = (x0 + x1) / 2.0
                y_low, y_high = (y0, y1) if y0 <= y1 else (y1, y0)
                vertical_segments.append((x, y_low, y_high))

        row_intervals = []
        for idx in range(len(boundaries) - 1):
            top = boundaries[idx]
            bottom = boundaries[idx + 1]
            mid_y = (top + bottom) / 2.0
            crossing_x = cluster_positions(
                [x for x, y_low, y_high in vertical_segments if y_low <= mid_y <= y_high]
            )
            row_intervals.append(
                {
                    "top": top,
                    "bottom": bottom,
                    "is_data": len(crossing_x) > 2,
                    "crossing_x": crossing_x,
                }
            )

        data_rows = [row for row in row_intervals if row["is_data"]]
        title_rows = [row for row in row_intervals if not row["is_data"]]

        for row in title_rows:
            title_items = []
            for wid, text, box in words:
                cx, cy = box_center(box)
                if row["top"] <= cy < row["bottom"]:
                    title_items.append((wid, text, cx, cy, box))
            ordered_title = order_label_items(title_items)
            title_ids = [item[0] for item in ordered_title]
            title_text = " ".join(item[1] for item in ordered_title)
            exceptions.append(
                "第{}页小节标题行 y={:.3f}-{:.3f}（仅外框竖线，无数据列竖线），"
                "不计数据行：text={!r} ids={}".format(
                    page, row["top"], row["bottom"], title_text, title_ids
                )
            )

        if not data_rows:
            exceptions.append("第{}页未找到数据行".format(page))
            page_row_counts[page] = 0
            continue

        num_data_rows = len(data_rows)
        all_crossing_x = []
        for row in data_rows:
            all_crossing_x.extend(row["crossing_x"])
        x_candidates = cluster_positions(all_crossing_x)
        min_support = max(1, (num_data_rows + 1) // 2)

        x_bounds = []
        rejected_x = []
        for x in x_candidates:
            support = sum(
                1
                for row in data_rows
                if any(abs(val - x) <= POS_TOL for val in row["crossing_x"])
            )
            if support >= min_support:
                x_bounds.append(x)
            else:
                y_vals = []
                for sx, y_low, y_high in vertical_segments:
                    if abs(sx - x) <= POS_TOL:
                        y_vals.extend((y_low, y_high))
                if y_vals:
                    rejected_x.append((x, support, min(y_vals), max(y_vals)))
        x_bounds.sort()
        num_cols = len(x_bounds) - 2

        for x, support, y_low, y_high in rejected_x:
            exceptions.append(
                "第{}页数据区疑点竖线 x={:.3f}（仅跨{}个数据行，y≈{:.3f}-{:.3f}），"
                "未计入列界；按{}列处理".format(
                    page, x, support, y_low, y_high, num_cols
                )
            )

        if num_cols <= 0:
            exceptions.append("第{}页列界不足：{}".format(page, len(x_bounds)))
            page_row_counts[page] = 0
            continue
        if page <= 95 and num_cols != 30:
            exceptions.append("第{}页列数为{}，与30列不符".format(page, num_cols))
        if page == 96 and num_cols != 6:
            exceptions.append("第{}页列数为{}，与6列不符".format(page, num_cols))

        page_rows = 0
        for row in data_rows:
            top = row["top"]
            bottom = row["bottom"]
            is_last_row = row is data_rows[-1]
            label_items = []
            cell_items = [[] for _ in range(num_cols)]
            unassigned = []

            for wid, text, box in words:
                cx, cy = box_center(box)
                in_row = top <= cy < bottom
                if is_last_row and top <= cy <= bottom:
                    in_row = True
                if not in_row:
                    continue
                if x_bounds[0] <= cx < x_bounds[1]:
                    label_items.append((wid, text, cx, cy, box))
                elif x_bounds[1] <= cx < x_bounds[-1]:
                    column_idx = bisect.bisect_right(x_bounds, cx) - 1
                    if 1 <= column_idx <= num_cols:
                        cell_items[column_idx - 1].append((wid, text, cx, cy, box))
                    else:
                        unassigned.append((wid, text, cx, cy))
                else:
                    unassigned.append((wid, text, cx, cy))

            if unassigned:
                exceptions.append(
                    "第{}页数据行 y={:.3f}-{:.3f} 有词中心未落入行名区或数据格：{}".format(
                        page,
                        top,
                        bottom,
                        [(w[0], w[1], round(w[2], 2), round(w[3], 2)) for w in unassigned],
                    )
                )

            ordered_label = order_label_items(label_items)
            label_ids = [item[0] for item in ordered_label]
            cells = []
            for col_idx, items in enumerate(cell_items, start=1):
                ordered_cell = sorted(items, key=lambda item: item[0])
                cell_ids = [item[0] for item in ordered_cell]
                cells.append(cell_ids)
                if len(cell_ids) > 1:
                    exceptions.append(
                        "第{}页数据行 y={:.3f}-{:.3f} 第{}列同格多词：ids={} text={!r}".format(
                            page,
                            top,
                            bottom,
                            col_idx,
                            cell_ids,
                            [item[1] for item in ordered_cell],
                        )
                    )

            if not any(cell_items):
                label_text = " ".join(item[1] for item in ordered_label)
                exceptions.append(
                    "第{}页数据行 y={:.3f}-{:.3f} 无数据格词，保留{}个空格："
                    "text={!r} label_ids={}".format(
                        page, top, bottom, num_cols, label_text, label_ids
                    )
                )

            output_rows.append(
                {
                    "page": page,
                    "top": round(top, 3),
                    "bottom": round(bottom, 3),
                    "label": label_ids,
                    "cells": cells,
                }
            )
            page_rows += 1
            total_cell_count += len(cells)
            total_word_count += len(label_ids) + sum(len(cell) for cell in cells)

        # Data-row height check (do not rely on uniform height filtering).
        heights = [row["bottom"] - row["top"] for row in data_rows]
        if max(heights) - min(heights) > 0.05:
            exceptions.append(
                "第{}页数据行线距不等（首行高{:.3f}，末行高{:.3f}，范围{:.3f}-{:.3f}），"
                "按全部横线边界取行".format(
                    page, heights[0], heights[-1], min(heights), max(heights)
                )
            )

        # Per-page data-area audit: duplicate IDs, missing words, extra words.
        input_ids = [word[0] for word in words]
        if len(input_ids) != len(set(input_ids)):
            exceptions.append("第{}页输入词号存在重复".format(page))

        output_ids = []
        for row in output_rows:
            if row["page"] != page:
                continue
            output_ids.extend(row["label"])
            for cell in row["cells"]:
                output_ids.extend(cell)
        if len(output_ids) != len(set(output_ids)):
            exceptions.append("第{}页输出词号存在重复".format(page))

        expected_ids = set()
        for wid, text, box in words:
            cx, cy = box_center(box)
            for row in data_rows:
                if row["top"] <= cy < row["bottom"]:
                    expected_ids.add(wid)
                    break
        missing_ids = sorted(expected_ids - set(output_ids))
        extra_ids = sorted(set(output_ids) - expected_ids)
        if missing_ids:
            exceptions.append("第{}页数据区漏词号：{}".format(page, missing_ids))
        if extra_ids:
            exceptions.append("第{}页数据区多出词号：{}".format(page, extra_ids))

        page_row_counts[page] = page_rows

    result = {"rows": output_rows, "exceptions": exceptions}
    with open("grid.json", "x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    elapsed = time.perf_counter() - start
    print("page_rows:", page_row_counts)
    print("total_rows:", len(output_rows))
    print("total_word_ids:", total_word_count)
    print("total_cells:", total_cell_count)
    print("elapsed_seconds: {:.4f}".format(elapsed))
    print("exceptions:")
    for item in exceptions:
        print("-", item)


if __name__ == "__main__":
    main()
