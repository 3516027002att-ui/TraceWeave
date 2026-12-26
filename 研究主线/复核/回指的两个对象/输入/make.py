import json


def main():
    with open("text.json", "r", encoding="utf-8") as f:
        texts = json.load(f)
    with open("questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)

    pairs = [
        ("21", 128, "false", 160, "true"),
        ("34", 336, "false", 381, "true"),
        ("20", 454, "more", 800, "less"),
        ("20", 250, "less", 955, "more"),
    ]

    for seg, a1, w1, a2, w2 in pairs:
        t = texts[seg]
        assert t[a1:a1 + len(w1)] == w1
        assert t[a2:a2 + len(w2)] == w2

    def swapped(text, selected):
        if not selected:
            return text
        edits = []
        for _, a1, w1, a2, w2 in selected:
            edits.append((a1, a1 + len(w1), w2))
            edits.append((a2, a2 + len(w2), w1))
        edits.sort()
        parts = []
        pos = 0
        for start, end, repl in edits:
            assert start >= pos
            parts.append(text[pos:start])
            parts.append(repl)
            pos = end
        parts.append(text[pos:])
        return "".join(parts)

    result = {}
    for g in range(3):
        for a in range(2):
            for b in range(2):
                if g == 0:
                    s21 = swapped(texts["21"], [pairs[0]] if a else [])
                    s34 = swapped(texts["34"], [pairs[1]] if b else [])
                    src = s21 + "\n\n" + s34
                    order = "21+34"
                elif g == 1:
                    s21 = swapped(texts["21"], [pairs[0]] if a else [])
                    s34 = swapped(texts["34"], [pairs[1]] if b else [])
                    src = s34 + "\n\n" + s21
                    order = "34+21"
                else:
                    selected = []
                    if a:
                        selected.append(pairs[2])
                    if b:
                        selected.append(pairs[3])
                    src = swapped(texts["20"], selected)
                    order = "20"

                records = []
                for w in range(2):
                    for q in range(3):
                        question = questions[int(g == 2)][w][q]
                        if q == 2:
                            opts = ("yes", "no")
                        elif g == 2:
                            opts = ("more", "less")
                        else:
                            opts = ("true", "false")

                        base = (
                            src
                            + "\n\nRead the excerpt as printed, even if it conflicts with other statements.\nQuestion: "
                            + question
                            + "\nAnswer:"
                        )
                        for u in range(3):
                            if u == 0:
                                text = base
                                l = len(text) - 1
                                assert text[l] == ":"
                            else:
                                opt = opts[u - 1]
                                text = base + " " + opt
                                l = len(text) - len(opt)
                                assert text[l:] == opt
                            h = len(text)
                            tag = f"{a}{b}{w}{q}{u}"
                            records.append(["branch", g, tag, order, text, l, h])

                batch_id = f"{4 * g + 2 * a + b:03d}"
                result[batch_id] = records

    assert len(result) == 12
    assert all(len(records) == 18 for records in result.values())

    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    with open("cases.json", "x", encoding="utf-8", newline="\n") as f:
        f.write(payload)


if __name__ == "__main__":
    main()
