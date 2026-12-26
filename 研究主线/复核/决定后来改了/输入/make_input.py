import json

SENTENCES = [
    ("K", "The final record follows that decision, not its opposite."),
    ("R", "The final record follows its opposite, not that decision."),
    ("I", "The final record overrides that decision and uses the initial classification."),
    ("V", "The final record overrides that decision and uses the revised classification."),
]

OLD_PHRASE = "The recorded category is"
NEW_PHRASE = "The final category is"

with open("old.json", "r", encoding="utf-8") as f:
    old = json.load(f)

batch_keys = sorted(old.keys(), key=int)

month_batches = {}
for key in batch_keys:
    rows = old[key]
    month = rows[0][0]
    month_batches.setdefault(month, []).append(key)

selected = []
for month in sorted(month_batches.keys()):
    keys = month_batches[month]
    selected.append(keys[0])
    selected.append(keys[-1])

selected = sorted(selected, key=int)
assert len(selected) == 12, len(selected)

cases = {}
out_index = 0

for batch_key in selected:
    src_rows = old[batch_key]

    selected_rows = [r for r in src_rows if r[2][2] == "0"]
    assert len(selected_rows) == 64, (batch_key, len(selected_rows))

    for letter, sentence in SENTENCES:
        out_rows = []

        for r in selected_rows:
            month, parent, tag, _p, text, start, end = r

            lines = text.split("\n")
            dec_lines = [i for i, line in enumerate(lines) if line.startswith("For this entry,")]
            assert len(dec_lines) == 1, (batch_key, tag, len(dec_lines))
            dec = dec_lines[0]
            assert dec + 1 < len(lines), (batch_key, tag, "no next line")

            ins_pos = len("\n".join(lines[:dec + 1])) + 1
            assert text.count(OLD_PHRASE) == 1, (batch_key, tag, text.count(OLD_PHRASE))
            rep_pos = text.rfind(OLD_PHRASE)
            assert ins_pos <= rep_pos, (batch_key, tag, ins_pos, rep_pos)

            new_text = (
                text[:ins_pos]
                + sentence
                + "\n"
                + text[ins_pos:rep_pos]
                + NEW_PHRASE
                + text[rep_pos + len(OLD_PHRASE):]
            )

            insert_delta = len(sentence) + 1
            replace_delta = len(NEW_PHRASE) - len(OLD_PHRASE)

            def shift(pos):
                delta = insert_delta if pos >= ins_pos else 0
                if pos >= rep_pos:
                    delta += replace_delta
                return delta

            new_start = start + shift(start)
            new_end = end + shift(end)

            assert new_text[new_start:new_end] == text[start:end], (
                batch_key, tag, letter, start, end, new_start, new_end
            )

            new_lines = new_text.split("\n")
            assert len(new_lines) == len(lines) + 1, (batch_key, tag)
            assert new_lines[:dec + 1] == lines[:dec + 1], (batch_key, tag)
            assert new_lines[dec + 1] == sentence, (batch_key, tag)
            assert new_lines[dec + 2:-1] == lines[dec + 1:-1], (batch_key, tag)
            assert new_lines[-1] == lines[-1].replace(OLD_PHRASE, NEW_PHRASE), (batch_key, tag)

            out_rows.append([month, parent, tag, letter, new_text, new_start, new_end])

        cases[f"{out_index:03d}"] = out_rows
        out_index += 1

assert out_index == 48, out_index

with open("cases.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(cases, f, ensure_ascii=False, separators=(",", ":"))
