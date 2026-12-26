import json
import math
import re
import xml.etree.ElementTree as ET
from decimal import Decimal, InvalidOperation


ALPHA_DEC = (Decimal("0.01"), Decimal("0.05"), Decimal("0.10"))
ALPHA_FLOAT = (0.01, 0.05, 0.10)
DELTA = Decimal("0.0005")
ZERO = Decimal("0")
ONE = Decimal("1")

P_RE = re.compile(r"^([0-9]*\.[0-9]{3})\s*(\*(?:\s*\*)*)?$")
NUM_RE = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
)

FILES = (
    ("w17", "w17.xml", ".t008", 8, " does not Granger cause ", "none"),
    ("w19", "w19.xml", ".t003", 6, " \u2192 ", "w19"),
    ("u03", "u03.xml", ".t007", 24, " is not the Granger reason for ", "u03"),
)

STAR_CODES = {
    "w19": {0: "000", 1: "011", 2: "001"},
    "u03": {0: "000", 1: "001", 2: "011", 3: "111"},
}


def local_name(tag):
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def descendants(element, name):
    result = []
    for item in element.iter():
        if item is element:
            continue
        if local_name(item.tag) == name:
            result.append(item)
    return result


def find_table_wrap(root, suffix):
    matches = []
    for element in root.iter():
        if local_name(element.tag) != "table-wrap":
            continue
        table_id = element.get("id")
        if table_id is not None and table_id.endswith(suffix):
            matches.append(element)
    if len(matches) != 1:
        raise ValueError("expected exactly one matching table-wrap")
    return matches[0]


def parse_number(text):
    if not NUM_RE.fullmatch(text):
        raise ValueError("invalid number")
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("invalid number") from exc
    if not value.is_finite():
        raise ValueError("invalid number")
    return value


def decimal_certification(value):
    return "".join("1" if value < alpha else "0" for alpha in ALPHA_DEC)


def float_certification(value):
    return "".join("1" if value < alpha else "0" for alpha in ALPHA_FLOAT)


def combine_codes(code1, code2):
    out = []
    for first, second in zip(code1, code2):
        if first == "1" and second == "1":
            out.append("3")
        elif first == "1":
            out.append("1")
        elif second == "1":
            out.append("2")
        else:
            out.append("0")
    return "".join(out)


def process_file(filename, suffix, expected_rows, separator, star_mode):
    tree = ET.parse(filename)
    root = tree.getroot()
    table_wrap = find_table_wrap(root, suffix)

    table_id = table_wrap.get("id")
    if table_id is None:
        raise ValueError("missing table id")

    feet = descendants(table_wrap, "table-wrap-foot")
    if not feet:
        note = ""
    else:
        if len(feet) != 1:
            raise ValueError("multiple table-wrap-foot elements")
        foot = feet[0]
        fns = descendants(foot, "fn")
        if fns:
            note = " ".join(
                normalize("".join(fn.itertext()))
                for fn in fns
            )
        else:
            note = normalize("".join(foot.itertext()))

    tables = descendants(table_wrap, "table")
    if len(tables) != 1:
        raise ValueError("expected exactly one table")
    table = tables[0]

    tbodies = [
        child for child in list(table)
        if local_name(child.tag) == "tbody"
    ]
    if len(tbodies) != 1:
        raise ValueError("expected exactly one tbody")
    tbody = tbodies[0]

    trs = [
        child for child in list(tbody)
        if local_name(child.tag) == "tr"
    ]
    if len(trs) != expected_rows:
        raise ValueError("unexpected row count")

    rows = []
    for tr in trs:
        tds = [
            child for child in list(tr)
            if local_name(child.tag) == "td"
        ]
        cells = [
            normalize("".join(td.itertext()))
            for td in tds
        ]

        minimum_cells = 5 if star_mode == "u03" else 3
        if len(cells) < minimum_cells:
            raise ValueError("not enough cells")

        first_cell = cells[0]
        parts = first_cell.split(separator)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError("invalid first cell")
        source, target = parts

        p_match = P_RE.fullmatch(cells[2])
        if p_match is None:
            raise ValueError("invalid p cell")

        p_string = p_match.group(1)
        stars_text = p_match.group(2)
        star_count = 0 if stars_text is None else stars_text.count("*")

        try:
            p_value = Decimal(p_string)
        except InvalidOperation as exc:
            raise ValueError("invalid p value") from exc

        if not (ZERO <= p_value <= ONE):
            raise ValueError("p value out of range")

        if star_mode == "w19":
            if star_count not in (0, 1, 2):
                raise ValueError("invalid w19 star count")
            code_star = STAR_CODES["w19"][star_count]
        elif star_mode == "u03":
            if star_count not in (0, 1, 2, 3):
                raise ValueError("invalid u03 star count")
            code_star = STAR_CODES["u03"][star_count]
        else:
            if star_count > 3:
                raise ValueError("invalid w17 star count")
            code_star = None

        upper_value = p_value + DELTA
        lower_value = p_value - DELTA
        if lower_value < ZERO:
            lower_value = ZERO

        code_p = decimal_certification(p_value)
        code_upper = decimal_certification(upper_value)
        code_lower = decimal_certification(lower_value)

        f_p = None
        code_f = None

        if star_mode == "u03":
            f_text = cells[1]
            if not NUM_RE.fullmatch(f_text):
                raise ValueError("invalid F value")
            try:
                f_value = float(f_text)
            except (ValueError, OverflowError) as exc:
                raise ValueError("invalid F value") from exc
            if not math.isfinite(f_value) or f_value < 0.0:
                raise ValueError("invalid F value")

            f_p = (13.0 / (13.0 + 2.0 * f_value)) ** 6.5
            if not math.isfinite(f_p):
                raise ValueError("invalid F probability")

            code_f = float_certification(f_p)

            df1 = parse_number(cells[-2])
            df2 = parse_number(cells[-1])
            if df1 != Decimal(2) or df2 != Decimal(13):
                raise ValueError("invalid degrees of freedom")

        rows.append([
            source,
            target,
            p_string,
            star_count,
            f_p,
            code_p,
            code_upper,
            code_lower,
            code_star,
            code_f,
        ])

    index = {}
    for row_index, row in enumerate(rows):
        source, target = row[0], row[1]
        if source == target:
            raise ValueError("self directed pair")
        key = (source, target)
        if key in index:
            raise ValueError("duplicate directed pair")
        index[key] = row_index

    for source, target in index:
        if (target, source) not in index:
            raise ValueError("missing reverse directed pair")

    pairs = []
    for row_index, row in enumerate(rows):
        reverse_index = index[(row[1], row[0])]
        if reverse_index == row_index:
            raise ValueError("invalid reverse pair")
        if row_index < reverse_index:
            row2 = rows[reverse_index]

            mask_p = combine_codes(row[5], row2[5])
            mask_upper = combine_codes(row[6], row2[6])
            mask_lower = combine_codes(row[7], row2[7])

            if row[8] is None or row2[8] is None:
                mask_star = None
            else:
                mask_star = combine_codes(row[8], row2[8])

            if row[9] is None or row2[9] is None:
                mask_f = None
            else:
                mask_f = combine_codes(row[9], row2[9])

            pairs.append([
                row_index + 1,
                reverse_index + 1,
                mask_p,
                mask_upper,
                mask_lower,
                mask_star,
                mask_f,
            ])

    if len(pairs) * 2 != len(rows):
        raise ValueError("unpaired rows")

    pairs.sort(key=lambda item: item[0])

    return {
        "id": table_id,
        "note": note,
        "rows": rows,
        "pairs": pairs,
    }


def main():
    output = {}
    for key, filename, suffix, expected_rows, separator, star_mode in FILES:
        output[key] = process_file(
            filename,
            suffix,
            expected_rows,
            separator,
            star_mode,
        )

    with open("cues.json", "x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
