import json

INPUT = "cases.json"
OUTPUT = "fresh.json"

TITLES = ("Capital goods", "Consumer goods")
SELECTION_SENTENCES = (
    "For this entry, the initial classification was used.",
    "For this entry, the revised classification was used.",
    "For this entry, the revised classification was rejected and the other was used.",
    "For this entry, the initial classification was rejected and the other was used.",
    "The record does not specify which classification was used for this entry.",
)
FINAL_LINE = "The recorded category is"


def load_rows():
    with open(INPUT, "r", encoding="utf-8") as f:
        source = json.load(f)

    selected = []
    for rows in source.values():
        for row in rows:
            m, j, r, p, text, b, e = row
            if (
                isinstance(m, str)
                and m.startswith("2025")
                and r == "A"
                and p == "Category"
            ):
                selected.append(row)

    selected.sort(key=lambda row: (row[0], row[1]))
    pairs = [(row[0], row[1]) for row in selected]
    if len(selected) != 38 or len(set(pairs)) != 38:
        raise ValueError(
            "2025 r=A p=Category selection mismatch: "
            f"rows={len(selected)}, unique={len(set(pairs))}"
        )
    return selected


def build_batch(m, j, text, b, e):
    segments = text.split("\n")
    if not (0 <= j and j + 1 < len(segments)):
        raise ValueError(f"invalid paragraph index: {m} {j}")
    if len(segments) != j + 2:
        raise ValueError(f"unexpected trailing paragraphs: {m} {j}")
    if not segments[j].startswith("Category"):
        raise ValueError(f"paragraph {j} is not the parent paragraph: {m}")
    if not (0 <= b < e <= len(text)):
        raise ValueError(f"invalid read span: {m} {j}")

    offset = 0
    for idx in range(j + 1):
        offset += len(segments[idx]) + 1
    if b != offset:
        raise ValueError(f"commodity span does not start at paragraph {j + 1}: {m} {j}")
    commodity = segments[j + 1]
    name = text[b:e]
    if not commodity.startswith(name):
        raise ValueError(f"commodity name is not at paragraph start: {m} {j}")

    prefix = segments[:j]
    rows = []
    for o in range(2):
        for i in range(2):
            for k in range(2):
                for t in range(2):
                    for s in range(5):
                        initial_line = f"Initial classification: {TITLES[i]}."
                        revised_line = f"Revised classification: {TITLES[k]}."
                        lines = list(prefix)
                        if o == 0:
                            lines.extend((initial_line, revised_line))
                        else:
                            lines.extend((revised_line, initial_line))

                        sentence = SELECTION_SENTENCES[s]
                        if t == 0:
                            lines.append(sentence)
                            commodity_line_index = len(lines)
                            lines.append(commodity)
                        else:
                            commodity_line_index = len(lines)
                            lines.append(commodity)
                            lines.append(sentence)
                        lines.append(FINAL_LINE)

                        new_text = "\n".join(lines)
                        commodity_start = (
                            len("\n".join(lines[:commodity_line_index])) + 1
                        )
                        if new_text[commodity_start:commodity_start + len(commodity)] != commodity:
                            raise ValueError(f"commodity position mismatch: {m} {j}")

                        name_start = commodity_start
                        name_end = name_start + len(name)
                        if new_text[name_start:name_end] != name:
                            raise ValueError(f"name span mismatch: {m} {j}")

                        is_start = len(new_text) - 2
                        is_end = len(new_text)
                        if new_text[is_start:is_end] != "is":
                            raise ValueError(f"final is span mismatch: {m} {j}")
                        if not new_text.endswith("\n" + FINAL_LINE):
                            raise ValueError(f"final line mismatch: {m} {j}")
                        if new_text.endswith("\n"):
                            raise ValueError(f"trailing newline in text: {m} {j}")

                        rows.append(
                            [m, j, f"{o}{i}{k}{t}{s}0", "", new_text, name_start, name_end]
                        )
                        rows.append(
                            [m, j, f"{o}{i}{k}{t}{s}1", "", new_text, is_start, is_end]
                        )
    if len(rows) != 160:
        raise ValueError(f"batch row count mismatch: {m} {j}")
    return rows


def main():
    selected = load_rows()
    output = {}
    for batch_index, row in enumerate(selected):
        m, j, _r, _p, text, b, e = row
        output[f"{batch_index:03d}"] = build_batch(m, j, text, b, e)

    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))

    with open(OUTPUT, "r", encoding="utf-8") as f:
        check = json.load(f)

    if list(check.keys()) != [f"{i:03d}" for i in range(38)]:
        raise ValueError("output batch keys mismatch")
    total = 0
    for batch_index, rows in enumerate(check.values()):
        if len(rows) != 160:
            raise ValueError(f"output batch {batch_index:03d} has {len(rows)} rows")
        m, j, _r, _p, original_text, original_b, original_e = selected[batch_index]
        original_name = original_text[original_b:original_e]
        expected_codes = []
        for o in range(2):
            for i in range(2):
                for k in range(2):
                    for t in range(2):
                        for s in range(5):
                            for u in range(2):
                                expected_codes.append(f"{o}{i}{k}{t}{s}{u}")
        if len(expected_codes) != 160:
            raise ValueError("internal code-order check failed")
        for row_index, row in enumerate(rows):
            if len(row) != 7:
                raise ValueError("output row width mismatch")
            if row[0] != m or row[1] != j:
                raise ValueError("output source key mismatch")
            if row[2] != expected_codes[row_index]:
                raise ValueError("output code or order mismatch")
            if row[3] != "":
                raise ValueError("output placeholder mismatch")
            new_text = row[4]
            if not isinstance(new_text, str) or new_text.endswith("\n"):
                raise ValueError("output text has trailing newline")
            if not new_text.endswith("\n" + FINAL_LINE):
                raise ValueError("output final line mismatch")
            if len(new_text.split("\n")) != j + 5:
                raise ValueError("output paragraph count mismatch")
            start, end = row[5], row[6]
            if not (0 <= start < end <= len(new_text)):
                raise ValueError("output read span out of bounds")
            if row[2][-1] == "0":
                if new_text[start:end] != original_name:
                    raise ValueError("output name read span mismatch")
            elif new_text[start:end] != "is":
                raise ValueError("output final is read span mismatch")
            expected_end = len(new_text) if row[2][-1] == "1" else start + len(original_name)
            if end != expected_end:
                raise ValueError("output read span end mismatch")
            total += 1
    if total != 6080:
        raise ValueError(f"total row count mismatch: {total}")

    print(f"批次: {len(check)}")
    print(f"总行数: {total}")
    print("异常: 无")


if __name__ == "__main__":
    main()
