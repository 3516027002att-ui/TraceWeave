import json
import re
from pathlib import Path


WORD_RE = re.compile(r"\b(?:initial|revised|used|rejected|use|ignore)\b")


def make_titles(o, i):
    if i == 0:
        first = "Initial classification: Capital goods."
        second = "Revised classification: Consumer goods."
    else:
        first = "Initial classification: Consumer goods."
        second = "Revised classification: Capital goods."
    if o == 1:
        first, second = second, first
    return [first, second]


def make_choice(f, n, a):
    if f == 0:
        sentence = (
            "For this entry, the initial classification was used and "
            "the revised classification was rejected."
        )
    else:
        sentence = (
            "For this entry, use the initial classification and "
            "ignore the revised classification."
        )
    mapping = {}
    if n == 1:
        mapping["initial"] = "revised"
        mapping["revised"] = "initial"
    if a == 1:
        if f == 0:
            mapping["used"] = "rejected"
            mapping["rejected"] = "used"
        else:
            mapping["use"] = "ignore"
            mapping["ignore"] = "use"
    if not mapping:
        return sentence
    return WORD_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), sentence)


def main():
    base_dir = Path(__file__).resolve().parent
    with open(base_dir / "fresh.json", "r", encoding="utf-8") as fh:
        fresh = json.load(fh)
    with open(base_dir / "groups.json", "r", encoding="utf-8") as fh:
        groups = json.load(fh)

    expected_batches = [f"{n:03d}" for n in range(38)]
    if list(fresh.keys()) != expected_batches:
        raise ValueError("unexpected batch keys or order")

    result = {}
    for batch, rows in fresh.items():
        sources = [row for row in rows if row[2] == "000000"]
        if len(sources) != 1:
            raise ValueError(f"{batch}: expected exactly one source row")
        month, j, _tag, _p, text, start, end = sources[0]
        product = text[start:end]

        month_info = groups["months"].get(month)
        if month_info is None:
            raise ValueError(f"{batch}: month {month!r} missing from groups")
        parent_groups = [
            grp for grp in month_info["groups"] if grp["parent"]["id"] == j
        ]
        if len(parent_groups) != 1:
            raise ValueError(f"{batch}: parent {j} not unique in {month}")
        children = parent_groups[0].get("children", [])
        if not children or children[0].get("name") != product:
            raise ValueError(f"{batch}: children[0] name does not match product")

        lines = text.split("\n")
        if len(lines) != j + 5:
            raise ValueError(f"{batch}: unexpected line count")
        prefix = lines[:j]
        original_sentence = lines[j + 3]
        last_line = lines[j + 4]
        if not original_sentence.startswith(product):
            raise ValueError(f"{batch}: product name not at sentence start")
        if last_line != "The recorded category is":
            raise ValueError(f"{batch}: unexpected final line")
        if text[start:end] != product:
            raise ValueError(f"{batch}: invalid source span")

        batch_rows = []
        for o in (0, 1):
            for i in (0, 1):
                titles = make_titles(o, i)
                for f in (0, 1):
                    for n in (0, 1):
                        for a in (0, 1):
                            choice = make_choice(f, n, a)
                            elements = prefix + titles + [
                                choice,
                                original_sentence,
                                last_line,
                            ]
                            base_text = "\n".join(elements)
                            name_start = sum(
                                len(element) + 1 for element in elements[: j + 3]
                            )
                            name_end = name_start + len(product)
                            if base_text[name_start:name_end] != product:
                                raise ValueError(f"{batch}: product span mismatch")
                            is_end = len(base_text)
                            is_start = is_end - 2
                            if base_text[is_start:is_end] != "is":
                                raise ValueError(f"{batch}: final is span mismatch")
                            for u in (0, 1, 2, 3):
                                if u == 0:
                                    out_text = base_text
                                    out_start, out_end = name_start, name_end
                                elif u == 1:
                                    out_text = base_text
                                    out_start, out_end = is_start, is_end
                                elif u == 2:
                                    out_text = base_text + " Capital goods"
                                    out_start = len(base_text) + 1
                                    out_end = len(out_text)
                                else:
                                    out_text = base_text + " Consumer goods"
                                    out_start = len(base_text) + 1
                                    out_end = len(out_text)
                                label = f"{o}{i}{f}{n}{a}{u}"
                                batch_rows.append(
                                    [
                                        month,
                                        j,
                                        label,
                                        "",
                                        out_text,
                                        out_start,
                                        out_end,
                                    ]
                                )
        if len(batch_rows) != 128:
            raise ValueError(f"{batch}: unexpected row count")
        result[batch] = batch_rows

    with open(
        base_dir / "cases.json", "w", encoding="utf-8", newline="\n"
    ) as fh:
        json.dump(result, fh, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
