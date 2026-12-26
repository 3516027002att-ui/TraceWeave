import json
import os
import re
from collections import defaultdict


MONTHS = [
    "2024-07",
    "2024-08",
    "2024-09",
    "2024-10",
    "2024-11",
    "2024-12",
    "2025-01",
    "2025-02",
    "2025-03",
    "2025-04",
    "2025-05",
    "2025-06",
]
TABLES = (7, 8)
FINE_BITS = (1, 2, 4)
WHOLE_BITS = (1, 2)
OUTPUT_PATH = "shared.json"


def fail(message):
    raise ValueError(message)


def nonempty(value):
    return value is not None and value != ""


def word_bag(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    text = re.sub(r"\s*\(\d+\)\s*$", "", text).strip()
    return tuple(sorted(re.findall(r"[a-z0-9]+", text.lower())))


def sign(value):
    if value < 0:
        return -1
    if value > 0:
        return 1
    return 0


def answers(world):
    table = world[1]
    ad = world[4]
    bd = world[5]
    return (table, sign(ad), sign(bd), sign(ad - bd))


def match_fine(world, actual, mask):
    if mask & 1 and world[1] != actual[1]:
        return False
    if mask & 2 and world[4] != actual[4]:
        return False
    if mask & 4 and world[5] != actual[5]:
        return False
    return True


def match_whole(world, actual, mask):
    if mask & 1 and (world[1], world[4]) != (actual[1], actual[4]):
        return False
    if mask & 2 and (world[1], world[5]) != (actual[1], actual[5]):
        return False
    return True


def purpose_diff_bits(world_answers, actual_answers, purpose):
    changed = 0
    for question in range(4):
        bit = 1 << question
        if purpose & bit and world_answers[question] != actual_answers[question]:
            changed |= bit
    return changed


def observation_entries(world_infos, actual, actual_answers, purpose, granularity):
    if granularity == "fine":
        bits = FINE_BITS
        max_mask = 7
        match = match_fine
    elif granularity == "whole":
        bits = WHOLE_BITS
        max_mask = 3
        match = match_whole
    else:
        fail("unknown granularity")

    sufficient = [False] * (max_mask + 1)
    for mask in range(max_mask + 1):
        ok = True
        for world, world_answers in world_infos:
            if match(world, actual, mask):
                if purpose_diff_bits(world_answers, actual_answers, purpose) != 0:
                    ok = False
                    break
        sufficient[mask] = ok

    minimal_masks = []
    for mask in range(max_mask + 1):
        if not sufficient[mask]:
            continue
        is_minimal = True
        for sub in range(max_mask + 1):
            if sub != mask and (sub & mask) == sub and sufficient[sub]:
                is_minimal = False
                break
        if is_minimal:
            minimal_masks.append(mask)
    minimal_masks.sort()

    entries = []
    for mask in minimal_masks:
        contribution = {}
        for bit in bits:
            if mask & bit:
                remaining = mask & ~bit
                changed = 0
                for world, world_answers in world_infos:
                    if match(world, actual, remaining):
                        changed |= purpose_diff_bits(
                            world_answers, actual_answers, purpose
                        )
                contribution[bit] = changed
            else:
                contribution[bit] = 0

        if granularity == "fine":
            entries.append(
                [
                    mask,
                    contribution[1],
                    contribution[2],
                    contribution[4],
                ]
            )
        else:
            entries.append(
                [
                    mask,
                    contribution[1],
                    contribution[2],
                ]
            )
    return entries


def minimal_result(worlds, actual):
    world_infos = [(world, answers(world)) for world in worlds]
    actual_answers = answers(actual)
    result = []
    for purpose in range(16):
        fine = observation_entries(
            world_infos, actual, actual_answers, purpose, "fine"
        )
        whole = observation_entries(
            world_infos, actual, actual_answers, purpose, "whole"
        )
        result.append([fine, whole])
    return result


def build_row_maps(hold_data):
    if not isinstance(hold_data, dict):
        fail("hold.json top level is not an object")
    row_maps = {}
    for month in MONTHS:
        filename = month + ".xlsx"
        if filename not in hold_data:
            fail("missing hold file: " + filename)
        file_data = hold_data[filename]
        if not isinstance(file_data, dict):
            fail("invalid hold file entry: " + filename)
        sheets = file_data.get("sheets")
        if not isinstance(sheets, dict):
            fail("missing sheets: " + filename)
        for table in TABLES:
            sheet_key = str(table)
            if sheet_key not in sheets:
                fail("missing sheet %s in %s" % (sheet_key, filename))
            sheet = sheets[sheet_key]
            if not isinstance(sheet, dict):
                fail("invalid sheet %s in %s" % (sheet_key, filename))
            rows = sheet.get("rows")
            if not isinstance(rows, list):
                fail("missing rows in %s sheet %s" % (filename, sheet_key))
            by_bag = defaultdict(list)
            for row in rows:
                if not isinstance(row, list) or len(row) != 4:
                    fail("invalid row in %s sheet %s" % (filename, sheet_key))
                row_number, bold, indent, columns = row
                if type(row_number) is not int:
                    fail("invalid row number in %s sheet %s" % (filename, sheet_key))
                if not isinstance(columns, list) or len(columns) != 7:
                    fail("invalid columns in %s sheet %s" % (filename, sheet_key))
                if bold is not False:
                    continue
                if row_number <= 10:
                    continue
                if not nonempty(columns[0]) or not nonempty(columns[1]):
                    continue
                bag = word_bag(columns[0])
                by_bag[bag].append((row_number, columns[3]))
            row_maps[(filename, table)] = by_bag
    return row_maps


def get_worlds(row_maps, bag_a, bag_b):
    worlds = []
    for month in MONTHS:
        filename = month + ".xlsx"
        for table in TABLES:
            by_bag = row_maps[(filename, table)]
            matches_a = by_bag.get(bag_a, [])
            matches_b = by_bag.get(bag_b, [])
            if len(matches_a) != 1 or len(matches_b) != 1:
                continue
            row_a, value_a = matches_a[0]
            row_b, value_b = matches_b[0]
            if row_a == row_b:
                continue
            if type(value_a) is not int or type(value_b) is not int:
                continue
            worlds.append(
                [month, table, row_a, row_b, value_a, value_b]
            )
    worlds.sort(key=lambda world: (world[0], world[1]))
    return worlds


def main():
    if os.path.exists(OUTPUT_PATH):
        fail("refusing to overwrite existing output: " + OUTPUT_PATH)

    for filename in ("groups.json", "hold.json", "dec.json"):
        if not os.path.isfile(filename):
            fail("missing input: " + filename)

    with open("groups.json", "r", encoding="utf-8") as handle:
        groups_data = json.load(handle)
    with open("hold.json", "r", encoding="utf-8") as handle:
        hold_data = json.load(handle)
    with open("dec.json", "r", encoding="utf-8") as handle:
        dec_data = json.load(handle)

    if not isinstance(dec_data, list):
        fail("dec.json top level is not a list")
    annual_headings = []
    for item in dec_data:
        if (
            isinstance(item, dict)
            and isinstance(item.get("text"), str)
            and item["text"].strip() == "Annual Summary for 2024"
        ):
            annual_headings.append(item)
    if len(annual_headings) != 1:
        fail("expected exactly one Annual Summary for 2024 heading")
    cut_id = annual_headings[0].get("id")
    if type(cut_id) is not int:
        fail("invalid Annual Summary for 2024 heading id")

    if not isinstance(groups_data, dict):
        fail("groups.json top level is not an object")
    months_data = groups_data.get("months")
    if not isinstance(months_data, dict):
        fail("groups.json has no months object")
    for month in MONTHS:
        if month not in months_data:
            fail("missing groups month: " + month)

    row_maps = build_row_maps(hold_data)
    global_heading_scopes = {}
    output_rows = []

    for month in MONTHS:
        month_data = months_data[month]
        if not isinstance(month_data, dict):
            fail("invalid month entry: " + month)
        groups = month_data.get("groups")
        if not isinstance(groups, list):
            fail("missing groups list: " + month)

        by_heading = defaultdict(list)
        for group in groups:
            if not isinstance(group, dict):
                fail("invalid group in " + month)
            parent = group.get("parent")
            if not isinstance(parent, dict) or type(parent.get("id")) is not int:
                fail("invalid parent in " + month)
            if month == "2024-12" and parent["id"] >= cut_id:
                continue
            heading = group.get("heading")
            scope = group.get("scope")
            if type(heading) is not int:
                fail("invalid heading in " + month)
            if scope not in ("exports", "imports"):
                fail("invalid scope in " + month)
            by_heading[heading].append(group)

        for heading in sorted(by_heading):
            heading_groups = by_heading[heading]
            scopes = {group.get("scope") for group in heading_groups}
            if len(scopes) != 1:
                fail("heading has conflicting directions: %s %s" % (month, heading))
            scope = next(iter(scopes))
            if heading in global_heading_scopes:
                if global_heading_scopes[heading] != scope:
                    fail("heading direction mismatch across months: %s" % heading)
            else:
                global_heading_scopes[heading] = scope

            table = 7 if scope == "exports" else 8
            children = []
            for group in heading_groups:
                group_children = group.get("children")
                if not isinstance(group_children, list):
                    fail("invalid children in %s heading %s" % (month, heading))
                for child in group_children:
                    if not isinstance(child, dict):
                        fail("invalid child in %s heading %s" % (month, heading))
                    child_id = child.get("id")
                    child_name = child.get("name")
                    if type(child_id) is not int:
                        fail("invalid child id in %s heading %s" % (month, heading))
                    if not isinstance(child_name, str):
                        fail("invalid child name in %s heading %s" % (month, heading))
                    children.append((child_id, child_name))
            children.sort(key=lambda child: child[0])

            child_count = len(children)
            for i in range(child_count):
                aid, aname = children[i]
                bag_a = word_bag(aname)
                for j in range(i + 1, child_count):
                    bid, bname = children[j]
                    bag_b = word_bag(bname)
                    worlds = get_worlds(row_maps, bag_a, bag_b)
                    actual = None
                    for world in worlds:
                        if world[0] == month and world[1] == table:
                            actual = world
                            break
                    if actual is None:
                        minimal = None
                    else:
                        minimal = minimal_result(worlds, actual)
                    output_rows.append(
                        [
                            month,
                            heading,
                            table,
                            aid,
                            bid,
                            worlds,
                            minimal,
                        ]
                    )

    output_rows.sort(key=lambda row: (row[0], row[1], row[3], row[4]))

    with open(OUTPUT_PATH, "x", encoding="utf-8") as handle:
        json.dump(
            output_rows,
            handle,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        handle.write("\n")

    missing_count = sum(1 for row in output_rows if row[6] is None)
    worlds_total = sum(len(row[5]) for row in output_rows)
    print("output_rows=%d" % len(output_rows))
    print("worlds_total=%d" % worlds_total)
    print("missing_minimal=%d" % missing_count)


if __name__ == "__main__":
    main()
