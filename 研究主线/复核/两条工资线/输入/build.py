import json


with open("passage.json", "r", encoding="utf-8") as f:
    passage = json.load(f)


def make_body(c, h, g):
    if c == 0:
        order = [str(i) for i in range(1, 13)]
    elif c == 1:
        order = ["1", "4", "5", "6"]
    else:
        order = ["6", "1", "4", "5"]

    parts = []
    for key in order:
        text = passage[key]
        if h == 1 and key in ("1", "4", "5"):
            text = text.replace("$5.00", "$5.05")
            if key == "1":
                text = text.replace("$4.99", "$5.04")
        if g == 0 and key == "6":
            text = text.replace("5.05", "5.00")
        parts.append(text)
    return "\n".join(parts)


direct_questions = [
    "In New Jersey, the minimum starting wage for the high-wage group in Table 3, in dollars per hour, is",
    "In New Jersey, the minimum starting wage for a zero wage gap in the formula, in dollars per hour, is",
    "The lower endpoint in dollars of the high-wage category for New Jersey stores is",
    "The lower endpoint in dollars of the zero-GAP category for New Jersey stores is",
]

question_templates = [
    "For a New Jersey store paying $W per hour in wave 1, is it in the high-wage group? The answer is",
    "For a New Jersey store paying $W per hour in wave 1, is its wage gap zero? The answer is",
    "For a New Jersey store paying $W per hour in wave 1, is it below the high-wage group? The answer is",
    "For a New Jersey store paying $W per hour in wave 1, is its wage gap positive? The answer is",
]

questions = [(q, ["5.00", "5.05"]) for q in direct_questions]
for wage in ("5.00", "4.99", "5.05"):
    for template in question_templates:
        questions.append((template.replace("$W", "$" + wage), ["yes", "no"]))


cases = {}
for c in range(3):
    for h in range(2):
        for g in range(2):
            body = make_body(c, h, g)
            rows = []
            for q, (question, candidates) in enumerate(questions):
                prefix = body + "\n" + question
                rows.append([
                    "1994-09",
                    c,
                    f"{q:02d}0",
                    f"{h}{g}",
                    prefix,
                    len(prefix) - 2,
                    len(prefix),
                ])
                for u, candidate in enumerate(candidates, start=1):
                    text = prefix + " " + candidate
                    start = len(prefix) + 1
                    rows.append([
                        "1994-09",
                        c,
                        f"{q:02d}{u}",
                        f"{h}{g}",
                        text,
                        start,
                        len(text),
                    ])
            cases[f"{c}{h}{g}"] = rows


with open("cases.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(cases, f, ensure_ascii=False, separators=(",", ":"))
