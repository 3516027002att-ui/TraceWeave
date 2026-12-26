import json
import re
from decimal import Decimal


FOOTNOTE_RE = re.compile(r"\s*\(\d+\)\s*$")
TOKEN_RE = re.compile(r"[a-z0-9]+")
AMOUNT_TOLERANCE = Decimal("50.5")


def is_nonempty(value):
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    return True


def name_tokens(name):
    if not isinstance(name, str):
        raise TypeError(f"name is not text: {name!r}")
    text = FOOTNOTE_RE.sub("", name.strip())
    return tuple(TOKEN_RE.findall(text.lower()))


def load_json(filename):
    with open(filename, "r", encoding="utf-8") as handle:
        return json.load(handle)


def collect_details(rows):
    eligible = []
    for row in rows:
        row_number, bold, _indent, values = row
        if len(values) < 7:
            raise ValueError(f"row {row_number} has fewer than 7 columns")
        a_name = values[0]
        b_value = values[1]
        if row_number > 10 and is_nonempty(a_name) and is_nonempty(b_value):
            eligible.append((row_number, bool(bold), values))

    eligible.sort(key=lambda item: item[0])
    details = []
    last_bold_row = None
    for row_number, bold, values in eligible:
        if bold:
            last_bold_row = row_number
        else:
            if last_bold_row is None:
                raise ValueError(f"detail row {row_number} has no bold row above it")
            details.append(
                {
                    "row_number": row_number,
                    "parent_row": last_bold_row,
                    "values": values,
                    "tokens": name_tokens(values[0]),
                }
            )
    return details


def amount_matches(value, sign, amount):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = Decimal(str(value))
    expected = Decimal(amount) * Decimal(1000) * Decimal(sign)
    same_direction = numeric == 0 or ((numeric > 0) == (sign > 0))
    within_tolerance = abs(numeric - expected) <= AMOUNT_TOLERANCE
    return same_direction and within_tolerance


def main():
    groups = load_json("groups.json")
    hold = load_json("hold.json")
    dec = load_json("dec.json")

    annual_title_ids = [
        item["id"]
        for item in dec
        if isinstance(item.get("text"), str)
        and item["text"].strip() == "Annual Summary for 2024"
    ]
    if len(annual_title_ids) != 1:
        raise ValueError(
            f"expected one Annual Summary for 2024 title, found {annual_title_ids!r}"
        )
    annual_title_id = annual_title_ids[0]

    months = [
        month
        for month in groups["months"].keys()
        if "2024-07" <= month <= "2025-06"
    ]

    result = []
    for month in months:
        workbook = hold[month + ".xlsx"]
        details_by_sheet = {
            7: collect_details(workbook["sheets"]["7"]["rows"]),
            8: collect_details(workbook["sheets"]["8"]["rows"]),
        }

        for group in groups["months"][month]["groups"]:
            parent = group["parent"]
            scope = group["scope"]
            if scope == "exports":
                expected_sheet = 7
            elif scope == "imports":
                expected_sheet = 8
            else:
                raise ValueError(f"unknown scope: {scope!r}")

            annual = (
                month == "2024-12"
                and parent["id"] >= annual_title_id
            )
            value_column = 6 if annual else 3

            for child in group["children"]:
                child_tokens = name_tokens(child["name"])
                child_bag = sorted(child_tokens)
                candidates = []

                for sheet_number in (7, 8):
                    for detail in details_by_sheet[sheet_number]:
                        row_tokens = detail["tokens"]
                        if sorted(row_tokens) != child_bag:
                            continue

                        same_order = row_tokens == child_tokens
                        direction_ok = sheet_number == expected_sheet
                        amount_ok = amount_matches(
                            detail["values"][value_column],
                            child["sign"],
                            child["amount"],
                        )
                        candidates.append(
                            [
                                sheet_number,
                                detail["row_number"],
                                detail["parent_row"],
                                same_order,
                                direction_ok,
                                amount_ok,
                            ]
                        )

                candidates.sort(key=lambda item: (item[0], item[1]))
                result.append([month, child["id"], annual, candidates])

    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")

    print(f"rows={len(result)}")


if __name__ == "__main__":
    main()
