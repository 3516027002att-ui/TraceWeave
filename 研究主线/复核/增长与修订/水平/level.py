#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线提取 Table 3 的季调实际水平，并核对两次发布间的修订。"""

import json
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


TITLE = "Table 3. Gross Domestic Product: Level and Change from Preceding Period"
UNIT = "Billions of chained (2017) dollars"
SEASONAL = "Seasonally adjusted at annual rates"
CHANGE = "Change from preceding period"
TOLERANCE = Decimal("0.000001")
FILE_RE = re.compile(r"^(\d{4})Q([1-4])_([23])\.xlsx$", re.IGNORECASE)

ITEMS = [
    ("GDP", "Gross domestic product (GDP)", "1"),
    ("消费", "Personal consumption expenditures", "2"),
    ("私人国内总投资", "Gross private domestic investment", "26"),
    ("出口", "Exports", "44"),
    ("进口", "Imports", "47"),
    ("政府", "Government consumption expenditures and gross investment", "50"),
]


def cell_value(raw_rows, row, col):
    """按 Excel 的 1 基行列号取值，越界返回 None。"""
    if row < 1 or row > len(raw_rows):
        return None
    values = raw_rows[row - 1]
    if col < 1 or col > len(values):
        return None
    return values[col - 1]


def normalized_text(value):
    return value.strip() if isinstance(value, str) else value


def parse_year(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        if float(value).is_integer():
            return int(value)
    match = re.match(r"^\s*(\d{4})(?:\s*r)?\s*$", str(value), re.IGNORECASE)
    return int(match.group(1)) if match else None


def parse_quarter(value):
    if not isinstance(value, str):
        return None
    match = re.match(r"^\s*Q([1-4])(?:\s*r)?\s*$", value, re.IGNORECASE)
    return int(match.group(1)) if match else None


def printed_line_number(value):
    """仅将带行号的行认定为数据行，返回原印刷行号字符串。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        if float(value).is_integer():
            return str(int(value))
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.isascii() and text.isdigit():
            return text
    return None


def to_tenths(value, row_number, line_text, field):
    """转为 0.1 十亿美元的整数倍；非数值原样返回，偏离容差记入异常。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value, None
    if not math.isfinite(float(value)):
        return value, (
            f"Excel行{row_number}（行{line_text}，{field}）为非有限数值 {value!r}，"
            "无法还原为0.1十亿美元整数倍"
        )

    number = Decimal(str(value))
    integer = int(
        (number * Decimal(10)).to_integral_value(rounding=ROUND_HALF_UP)
    )
    deviation = abs(number - Decimal(integer) / Decimal(10))
    issue = None
    if deviation > TOLERANCE:
        issue = (
            f"Excel行{row_number}（行{line_text}，{field}）原值 {value!r} "
            f"偏离0.1十亿美元整数倍 {deviation}，超过1e-6；已取整为 {integer}"
        )
    return integer, issue


def find_table3_sheet(workbook, issues):
    if "Table 3" in workbook.sheetnames:
        return workbook["Table 3"]
    for name in workbook.sheetnames:
        sheet = workbook[name]
        try:
            first = sheet.cell(1, 1).value
        except Exception:
            first = None
        if normalized_text(first) == TITLE:
            issues.append(f"未找到名为 'Table 3' 的工作表，按标题定位到 {name!r}")
            return sheet
    raise ValueError("工作簿中未找到 Table 3 工作表")


def choose_columns(raw_rows, filename):
    """核对表头并选出前一季、本季实际水平列及本季 Change 列。"""
    issues = []
    max_col = max((len(row) for row in raw_rows), default=0)

    title = cell_value(raw_rows, 1, 1)
    if normalized_text(title) != TITLE:
        issues.append(f"Table 3 标题不符：{title!r}")

    for row_number in range(2, 6):
        marker = cell_value(raw_rows, row_number, 1)
        if normalized_text(marker) != "Line":
            issues.append(f"A{row_number} 未标注 'Line'：{marker!r}")

    levels = {}
    for col in range(1, max_col + 1):
        h2 = cell_value(raw_rows, 2, col)
        h3 = cell_value(raw_rows, 3, col)
        h4 = cell_value(raw_rows, 4, col)
        h5 = cell_value(raw_rows, 5, col)
        if normalized_text(h2) != UNIT or normalized_text(h3) != SEASONAL:
            continue
        year = parse_year(h4)
        quarter = parse_quarter(h5)
        if year is None or quarter is None:
            issues.append(
                f"{get_column_letter(col)} 列年季名无法解析：{h4!r}, {h5!r}"
            )
            continue
        key = (year, quarter)
        if key in levels:
            issues.append(
                f"{get_column_letter(col)} 列与 "
                f"{get_column_letter(levels[key])} 列重复表示 {year}Q{quarter}"
            )
        else:
            levels[key] = col

    if len(levels) < 2:
        raise ValueError("未找到足够的季调实际水平列")

    current_key = max(levels)
    current_year, current_quarter = current_key
    if current_quarter == 1:
        previous_key = (current_year - 1, 4)
    else:
        previous_key = (current_year, current_quarter - 1)
    if previous_key not in levels:
        raise ValueError(
            f"未找到 {current_year}Q{current_quarter} 的上一季实际水平列"
        )

    previous_col = levels[previous_key]
    current_col = levels[current_key]
    if previous_col >= current_col:
        issues.append(
            f"上一季列 {get_column_letter(previous_col)} 不在本季列 "
            f"{get_column_letter(current_col)} 左侧"
        )

    file_match = FILE_RE.match(filename)
    if not file_match:
        issues.append(f"文件名不符合 YYYYQn_2/3.xlsx 规则：{filename!r}")
    else:
        file_key = (int(file_match.group(1)), int(file_match.group(2)))
        if file_key != current_key:
            issues.append(
                f"文件名季度 {file_key[0]}Q{file_key[1]} 与工作表最新实际季度 "
                f"{current_year}Q{current_quarter} 不一致"
            )

    change_columns = []
    for col in range(1, max_col + 1):
        h2 = cell_value(raw_rows, 2, col)
        h3 = cell_value(raw_rows, 3, col)
        h4 = cell_value(raw_rows, 4, col)
        h5 = cell_value(raw_rows, 5, col)
        if normalized_text(h2) != UNIT or normalized_text(h3) != CHANGE:
            continue
        if (parse_year(h4), parse_quarter(h5)) == current_key:
            change_columns.append(col)

    if len(change_columns) != 1:
        raise ValueError(
            f"未能唯一确定 {current_year}Q{current_quarter} 的 Change 列："
            f"{[get_column_letter(c) for c in change_columns]}"
        )
    change_col = change_columns[0]

    # 再次核对三个被选列的关键表头原值。
    for col in (previous_col, current_col):
        if normalized_text(cell_value(raw_rows, 2, col)) != UNIT:
            issues.append(f"{get_column_letter(col)} 列单位不符")
        if normalized_text(cell_value(raw_rows, 3, col)) != SEASONAL:
            issues.append(f"{get_column_letter(col)} 列未季调")
    if normalized_text(cell_value(raw_rows, 2, change_col)) != UNIT:
        issues.append(f"{get_column_letter(change_col)} 列单位不符")
    if normalized_text(cell_value(raw_rows, 3, change_col)) != CHANGE:
        issues.append(f"{get_column_letter(change_col)} 列不是 Change from preceding period")

    return (previous_col, current_col, change_col), issues


def extract_file(path):
    issues = []
    sheet_name = "Table 3"
    try:
        workbook = load_workbook(
            filename=str(path), read_only=True, data_only=True
        )
        try:
            worksheet = find_table3_sheet(workbook, issues)
            sheet_name = worksheet.title
            raw_rows = list(worksheet.iter_rows(values_only=True))
        finally:
            workbook.close()
    except Exception as exc:
        return {
            "sheet": sheet_name,
            "columns": [],
            "headers": [],
            "rows": [],
            "issues": [f"读取或定位 Table 3 失败：{type(exc).__name__}: {exc}"],
        }

    try:
        columns, column_issues = choose_columns(raw_rows, path.name)
    except Exception as exc:
        issues.append(f"核对或选择表头失败：{type(exc).__name__}: {exc}")
        return {
            "sheet": sheet_name,
            "columns": [],
            "headers": [],
            "rows": [],
            "issues": issues,
        }
    issues.extend(column_issues)

    selected = tuple(columns)
    column_letters = [get_column_letter(col) for col in selected]
    headers = [
        [cell_value(raw_rows, row, col) for row in range(2, 6)]
        for col in selected
    ]

    rows = []
    field_labels = ("上季", "本季", "差")
    for row_number in range(1, len(raw_rows) + 1):
        line_text = printed_line_number(cell_value(raw_rows, row_number, 1))
        if line_text is None:
            continue

        name = cell_value(raw_rows, row_number, 2)
        converted = []
        row_issues = []
        for col, field in zip(selected, field_labels):
            raw_value = cell_value(raw_rows, row_number, col)
            value, issue = to_tenths(
                raw_value, row_number, line_text, field
            )
            converted.append(value)
            if issue is not None:
                row_issues.append(issue)

        if all(type(value) is int for value in converted):
            calculated_change = converted[1] - converted[0]
            integer_error = calculated_change - converted[2]
            if abs(integer_error) > 1:
                row_issues.append(
                    f"Excel行{row_number}（行{line_text}，{name!r}）两期差 "
                    f"{calculated_change} 与差栏 {converted[2]} 的整型误差 "
                    f"{integer_error} 绝对值大于1；保留差栏原值"
                )

        rows.append(
            [
                row_number,
                line_text,
                name,
                converted[0],
                converted[1],
                converted[2],
            ]
        )
        issues.extend(row_issues)

    return {
        "sheet": sheet_name,
        "columns": column_letters,
        "headers": headers,
        "rows": rows,
        "issues": issues,
    }


def annualized_rate(previous_tenths, current_tenths):
    if previous_tenths is None or current_tenths is None:
        return None
    if previous_tenths <= 0 or current_tenths < 0:
        return None
    return ((current_tenths / previous_tenths) ** 4 - 1.0) * 100.0


def level_direction(revision):
    if revision > 0.05:
        return "上修"
    if revision < -0.05:
        return "下修"
    return "未决"


def row_for_item(entry, line_text):
    for row in entry["rows"]:
        if row[1] == line_text:
            if all(type(value) is int for value in row[3:6]):
                return row
            return None
    return None


def build_report_records(results, paths):
    by_quarter = {}
    for path in paths:
        match = FILE_RE.match(path.name)
        if not match:
            continue
        quarter = f"{match.group(1)}Q{match.group(2)}"
        by_quarter.setdefault(quarter, {})[match.group(3)] = path.name

    records = []
    for quarter in sorted(
        by_quarter, key=lambda text: (int(text[:4]), int(text[5]))
    ):
        pair = by_quarter[quarter]
        if "2" not in pair or "3" not in pair:
            records.append(
                {"quarter": quarter, "error": "缺少 _2 或 _3 发布，无法核对"}
            )
            continue

        entry2 = results[pair["2"]]
        entry3 = results[pair["3"]]
        for label, _name, line_text in ITEMS:
            row2 = row_for_item(entry2, line_text)
            row3 = row_for_item(entry3, line_text)
            if row2 is None or row3 is None:
                records.append(
                    {
                        "quarter": quarter,
                        "item": label,
                        "line": line_text,
                        "error": "任一次发布的该项水平为空或非数值",
                    }
                )
                continue

            previous2, current2 = row2[3], row2[4]
            previous3, current3 = row3[3], row3[4]
            rate2 = annualized_rate(previous2, current2)
            rate3 = annualized_rate(previous3, current3)
            if rate2 is None or rate3 is None:
                records.append(
                    {
                        "quarter": quarter,
                        "item": label,
                        "line": line_text,
                        "error": "水平非正或缺失，无法计算年化率",
                    }
                )
                continue

            current2_level = current2 / 10.0
            current3_level = current3 / 10.0
            level_revision = current3_level - current2_level
            records.append(
                {
                    "quarter": quarter,
                    "item": label,
                    "line": line_text,
                    "previous2": previous2 / 10.0,
                    "current2": current2_level,
                    "previous3": previous3 / 10.0,
                    "current3": current3_level,
                    "rate2": rate2,
                    "rate3": rate3,
                    "rate_revision": rate3 - rate2,
                    "level_revision": level_revision,
                    "direction": level_direction(level_revision),
                }
            )
    return records


def render_report(records):
    lines = [
        "两次发布核对（Table 3；实际水平，季调年率，Billions of chained (2017) dollars）",
        "年化率=((本季实际水平/上季实际水平)^4-1)*100%；年化率修订=_3-_2，单位百分点(pp)。",
        "当季水平修订=(_3本季实际水平-_2本季实际水平)，单位十亿美元；"
        "Δ>+0.05 上修，Δ<-0.05 下修，其余（含0）未决。",
    ]
    current_quarter = None
    for record in records:
        if record["quarter"] != current_quarter:
            current_quarter = record["quarter"]
            lines.append("")
            lines.append(f"[{current_quarter}]")
        if "error" in record:
            if "item" in record:
                lines.append(
                    f"  {record['item']}（Line {record['line']}）：{record['error']}"
                )
            else:
                lines.append(f"  {record['error']}")
            continue
        lines.append(
            "  {item}（Line {line}）：年化率 _2={rate2:.4f}% _3={rate3:.4f}% "
            "修订={rate_revision:+.4f}pp；当季水平 _2={current2:.1f} "
            "_3={current3:.1f} 修订={level_revision:+.1f} 方向={direction}".format(
                **record
            )
        )
    return lines


def run_full():
    paths = sorted(
        (
            path
            for path in Path(".").glob("*.xlsx")
            if not path.name.startswith("~$")
        ),
        key=lambda path: path.name,
    )
    results = {}
    for path in paths:
        results[path.name] = extract_file(path)

    with open("levels.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

    total_rows = sum(len(entry["rows"]) for entry in results.values())
    total_issues = sum(len(entry["issues"]) for entry in results.values())
    print(
        f"正式运行完成：读取 {len(paths)} 份工作簿，写入 levels.json"
        f"（{len(results)} 个顶层键、{total_rows} 行）；issues 共 {total_issues} 条。"
    )
    for name in sorted(results):
        for issue in results[name]["issues"]:
            print(f"  [{name}] {issue}")

    records = build_report_records(results, paths)
    for line in render_report(records):
        print(line)


def self_test_extract():
    paths = [Path("2024Q1_2.xlsx"), Path("2024Q4_2.xlsx")]
    results = {path.name: extract_file(path) for path in paths}
    first = results["2024Q1_2.xlsx"]
    fourth = results["2024Q4_2.xlsx"]

    assert len(first["rows"]) == 72
    assert len(fourth["rows"]) == 72
    assert first["sheet"] == "Table 3"
    assert fourth["sheet"] == "Table 3"
    assert first["columns"] == ["M", "N", "Q"]
    assert fourth["columns"] == ["M", "N", "Q"]
    assert first["rows"][0] == [
        6,
        "1",
        "Gross domestic product (GDP)",
        226793,
        227498,
        706,
    ]
    assert first["headers"][1] == [UNIT, SEASONAL, 2024, "Q1 r"]
    assert first["headers"][2][1] == CHANGE
    assert first["issues"] == []
    assert fourth["issues"] == []

    row61 = next(row for row in fourth["rows"] if row[1] == "61")
    row62 = next(row for row in fourth["rows"] if row[1] == "62")
    assert row61[0] == 66 and row61[5] == "...."
    assert row62[0] == 68
    assert row62[2] == "Gross domestic income (GDI) 1"
    assert row62[3] == 231457
    assert row62[4] == "...." and row62[5] == "...."
    assert all(len(row) == 6 for entry in results.values() for row in entry["rows"])

    print(
        "小范围自测 extract 通过：2 份文件、各 72 行；列 M/N/Q；"
        "空值保留为原值 '....'。"
    )
    return 0


def self_test_pair():
    paths = [Path("2024Q1_2.xlsx"), Path("2024Q1_3.xlsx")]
    results = {path.name: extract_file(path) for path in paths}
    records = build_report_records(results, paths)

    assert len(records) == 6
    by_item = {record["item"]: record for record in records}
    gdp = by_item["GDP"]
    consumption = by_item["消费"]
    assert abs(gdp["level_revision"] - 9.0) < 1e-9
    assert gdp["direction"] == "上修"
    assert abs(gdp["rate_revision"] - 0.1603) < 0.0002
    assert abs(consumption["level_revision"] - (-20.8)) < 1e-9
    assert consumption["direction"] == "下修"
    expected_gdp_rate = ((227498 / 226793) ** 4 - 1.0) * 100.0
    assert abs(gdp["rate2"] - expected_gdp_rate) < 1e-12

    print("小范围自测 pair 通过：2024Q1 六项均可比较，修订与方向计算正确。")
    for line in render_report(records):
        print(line)
    return 0


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if len(argv) == 1:
        run_full()
        return 0
    if argv[1:] == ["--self-test", "extract"]:
        return self_test_extract()
    if argv[1:] == ["--self-test", "pair"]:
        return self_test_pair()
    print(
        "用法: python level.py | python level.py --self-test extract | "
        "python level.py --self-test pair",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
