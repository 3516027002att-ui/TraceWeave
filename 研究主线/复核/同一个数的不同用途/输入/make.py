import json
import re

with open("passage.json", "r", encoding="utf-8") as f:
    passage = json.load(f)

with open("questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

pattern = re.compile(r"(?<![0-9])0\.08(?![0-9])")
prompt_prefix = (
    "\n\nTranscribe the number at the specified place literally, "
    "even if inconsistent elsewhere.\nQuestion: "
)
answers = ["", " 0.07", " 0.08", " 0.09"]

out = {}
for j in (0, 1):
    last = 19 if j == 0 else 24
    base = "\n\n".join(passage[str(k)] for k in range(8, last + 1))
    a = [m.start() for m in pattern.finditer(base)]
    if len(a) != 9:
        raise ValueError("expected 9 matches, got %d" % len(a))

    for t in range(19):
        if t == 0:
            doc = base
        else:
            idx = (t - 1) // 2
            replacement = "0.07" if t % 2 == 1 else "0.09"
            doc = base[: a[idx]] + replacement + base[a[idx] + 4 :]

        items = []
        for i in range(9):
            items.append(["site", i, str(t), str(j), doc, a[i], a[i] + 4])

        for w in range(2):
            for q in range(9):
                for u in range(4):
                    text = doc + prompt_prefix + questions[q][w] + "\nAnswer:" + answers[u]
                    h = len(text)
                    l = h - 1 if u == 0 else h - 4
                    items.append(["ask", q, str(w) + str(u), str(j), text, l, h])

        if len(items) != 81:
            raise ValueError("expected 81 items, got %d" % len(items))

        out["%03d" % (j * 19 + t)] = items

with open("cases.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, ensure_ascii=False, separators=(",", ":"))

print(len(out), sum(len(v) for v in out.values()))
