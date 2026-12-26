import glob
import json
import os
import re


TOKEN_RE = re.compile(r"\$[0-9]+(?:\.[0-9]+)?|[A-Za-z]+")
SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")


def protected_us_dots(text):
    dots = set()
    pos = 0
    while True:
        pos = text.find("U.S.", pos)
        if pos < 0:
            return dots
        dots.add(pos + 1)
        dots.add(pos + 3)
        pos += 4


def scan_paragraph(doc_name, para_id, text, protect, records):
    protected = protected_us_dots(text) if protect else ()
    start = 0
    bounds = []
    for match in SENTENCE_END_RE.finditer(text):
        if match.start() in protected:
            continue
        bounds.append((start, match.end()))
        start = match.end()
    if start < len(text):
        bounds.append((start, len(text)))

    for sent_start, sent_end in bounds:
        words = []
        spans = []
        amounts = []
        for match in TOKEN_RE.finditer(text, sent_start, sent_end):
            raw = match.group(0)
            words.append(raw.lower())
            spans.append((match.start(), match.end()))
            amounts.append(raw.startswith("$"))

        n = len(words)
        if n < 3:
            continue

        for i in range(n - 1):
            first_word = words[i]
            for j in range(i + 1, n):
                if first_word != words[j]:
                    continue
                max_len = min(j - i, n - 1 - j)
                if max_len <= 0:
                    continue
                for length in range(1, max_len + 1):
                    if words[i + length - 1] != words[j + length - 1]:
                        break
                    if (
                        i > 0
                        and words[i - 1] == words[j - 1]
                        and i + length < j
                    ):
                        continue
                    records.append(
                        (
                            doc_name,
                            para_id,
                            spans[i][0],
                            spans[i + length - 1][1],
                            spans[j][0],
                            spans[j + length - 1][1],
                            length,
                            spans[i + length][0],
                            spans[i + length][1],
                            spans[j + length][0],
                            spans[j + length][1],
                            int(amounts[i + length]) + int(amounts[j + length]),
                        )
                    )


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    plain = []
    protect = []

    with open(os.path.join(base, "inputs.json"), "r", encoding="utf-8") as f:
        entries = json.load(f)
    for entry in entries:
        scan_paragraph(entry["id"], 0, entry["body"], False, plain)
        scan_paragraph(entry["id"], 0, entry["body"], True, protect)

    body_pattern = os.path.join(base, "正文", "*.json")
    for path in sorted(glob.glob(body_pattern)):
        doc_name = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            paragraphs = json.load(f)
        for paragraph in paragraphs:
            scan_paragraph(
                doc_name, paragraph["id"], paragraph["text"], False, plain
            )
            scan_paragraph(
                doc_name, paragraph["id"], paragraph["text"], True, protect
            )

    result = {
        "plain": [list(row) for row in sorted(set(plain))],
        "protect": [list(row) for row in sorted(set(protect))],
    }
    with open(
        os.path.join(base, "candidates.json"), "w", encoding="utf-8", newline="\n"
    ) as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
