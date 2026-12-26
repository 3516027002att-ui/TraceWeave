import calendar
import datetime
import decimal
import hashlib
import json
import os
import re
import sys

from openpyxl import load_workbook


EXPECTED_TITLES = {
    "7": "Exhibit 7. U.S. Exports of Goods by End-Use Category and Commodity",
    "8": "Exhibit 8. U.S. Imports of Goods by End-Use Category and Commodity",
}

MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

FILENAME_RE = re.compile(r"^(\d{4})-(\d{2})$")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_filename_month(path):
    base = os.path.splitext(os.path.basename(path))[0]
    match = FILENAME_RE.fullmatch(base)
    if not match:
        return None, None, "文件名不是 YYYY-MM.xlsx 格式，无法核对月份"
    year = int(match.group(1))
    month = int(match.group(2))
    if not 1 <= month <= 12:
        return None, None, f"文件名月份无效：{match.group(2)}"
    return year, month, ""


def year_matches(value, year):
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, int):
        return value == year
    if isinstance(value, float):
        return value.is_integer() and int(value) == year
    text = str(value).strip()
    return re.fullmatch(rf"{year}(?:\s*\(R\))?", text) is not None


def json_default(value):
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return str(value)
    raise TypeError(f"无法序列化的值类型：{type(value).__name__}")


def first_column_style(cell, sheet_key, row_number):
    font = getattr(cell, "font", None)
    alignment = getattr(cell, "alignment", None)
    bold = getattr(font, "bold", None) if font is not None else None
    indent = getattr(alignment, "indent", None) if alignment is not None else None

    problems = []
    if getattr(cell, "has_style", False) is not True:
        problems.append("无显式样式")
    if font is None:
        problems.append("字体缺失")
    elif bold is None:
        problems.append("加粗属性缺失")
    if alignment is None:
        problems.append("对齐样式缺失")
    elif indent is None:
        problems.append("缩进属性缺失")

    if bold is None:
        bold = False
    if indent is None:
        indent = 0.0

    error = ""
    if problems:
        error = (
            f"表{sheet_key} 第{row_number}行第一列样式缺失："
            + "、".join(problems)
        )
    return bool(bold), indent, error


def read_one_sheet(ws, sheet_key, expected_year, expected_month, base_error):
    errors = []
    if base_error:
        errors.append(base_error)

    expected_months = MONTH_NAMES if expected_month is None else (
        MONTH_NAMES[expected_month - 1],
    )

    title_actual = None
    header_row = None
    header_month = None
    header_year = None

    started = False
    rows = []
    pending = []

    for row in ws.iter_rows(min_row=1, min_col=1, max_col=7):
        row_number = row[0].row
        values = [cell.value for cell in row]

        first_value = values[0]
        if title_actual is None and isinstance(first_value, str):
            stripped = first_value.strip()
            if stripped.startswith("Exhibit "):
                title_actual = first_value

        if (
            header_row is None
            and isinstance(first_value, str)
            and re.match(r"^Item\s*\(", first_value.strip(), re.IGNORECASE)
        ):
            header_row = row_number
            header_month = values[1] if len(values) > 1 else None

        if header_row is not None and row_number == header_row + 1:
            header_year = values[1] if len(values) > 1 else None

        bold, indent, style_error = first_column_style(
            row[0], sheet_key, row_number
        )
        record = [row_number, bold, indent, values]
        style_errors = (style_error,) if style_error else ()

        is_data = any(value is not None and value != "" for value in values)
        if is_data:
            started = True
            if pending:
                for pending_record, pending_errors in pending:
                    rows.append(pending_record)
                    errors.extend(pending_errors)
                pending.clear()
            rows.append(record)
            errors.extend(style_errors)
        elif started:
            pending.append((record, style_errors))

    if not started:
        errors.append(f"表{sheet_key} 未找到有数据的行")

    expected_title = EXPECTED_TITLES[sheet_key]
    if title_actual is None:
        errors.append(f"表{sheet_key} 未找到标题")
    elif title_actual.strip() != expected_title:
        errors.append(
            f"表{sheet_key} 标题不符：期望“{expected_title}”，实际“{title_actual}”"
        )

    if header_row is None:
        errors.append(f"表{sheet_key} 未找到表头")
    else:
        if expected_month is None:
            pass
        elif not isinstance(header_month, str) or (
            header_month.strip().casefold() != expected_months[0].casefold()
        ):
            errors.append(
                f"表{sheet_key} 月份不符：期望“{expected_months[0]}”，"
                f"实际“{header_month}”"
            )
        if expected_year is None:
            pass
        elif not year_matches(header_year, expected_year):
            errors.append(
                f"表{sheet_key} 年份不符：期望“{expected_year}”，"
                f"实际“{header_year}”"
            )

    return {
        "name": ws.title,
        "rows": rows,
        "error": "；".join(errors),
    }


def empty_sheet(message):
    return {"name": "", "rows": [], "error": message}


def process_workbook(path):
    try:
        digest = sha256_file(path)
    except Exception as exc:
        digest = ""
        sha_error = f"读取原件摘要失败：{exc}"
    else:
        sha_error = ""

    expected_year, expected_month, month_error = parse_filename_month(path)
    base_error = month_error or sha_error

    workbook = None
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        message = f"工作簿读取失败：{exc}"
        if base_error:
            message = f"{base_error}；{message}"
        sheets = {
            "7": empty_sheet(message),
            "8": empty_sheet(message),
        }
    else:
        sheets = {}
        try:
            for key in ("7", "8"):
                if key not in workbook.sheetnames:
                    message = f"未找到工作表 {key}（未换表）"
                    if base_error:
                        message = f"{base_error}；{message}"
                    sheets[key] = empty_sheet(message)
                    continue

                ws = workbook[key]
                try:
                    sheets[key] = read_one_sheet(
                        ws,
                        key,
                        expected_year,
                        expected_month,
                        base_error,
                    )
                except Exception as exc:
                    message = f"表{key} 读取失败：{exc}"
                    if base_error:
                        message = f"{base_error}；{message}"
                    sheets[key] = {
                        "name": ws.title,
                        "rows": [],
                        "error": message,
                    }
        finally:
            workbook.close()

    return {"sha256": digest, "sheets": sheets}


def find_xlsx_files(input_path):
    if not os.path.isdir(input_path):
        raise NotADirectoryError(f"输入路径不是目录：{input_path}")
    files = []
    for root, dirs, names in os.walk(input_path):
        dirs.sort()
        for name in sorted(names):
            if name.lower().endswith(".xlsx"):
                files.append(os.path.join(root, name))
    files.sort(key=lambda p: os.path.relpath(p, input_path))
    return files


def main(argv):
    if len(argv) != 3:
        sys.stderr.write("用法：python -B cells.py <输入目录> <输出文件>\n")
        return 2

    input_path = argv[1]
    output_path = argv[2]

    files = find_xlsx_files(input_path)
    result = {}
    for path in files:
        filename = os.path.basename(path)
        result[filename] = process_workbook(path)

    with open(output_path, "x", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
