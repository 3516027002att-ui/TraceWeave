"""按段号与行几何分离纯文字、原件排版与页码。无网络，不保存整份报告到版本库。"""

import re
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = "3e347d04913c8fcc180c10efec372681554f3d735a7f0b2e6c7d991ddbb29c11"
COUNTS = {"A": [5, 7, 6, 5], "B": [5, 4, 3, 3, 4, 4, 3], "C": [3, 5, 8, 3, 4, 5, 6]}
IDS = [
    f"{a}.{j}" + (f".{i}" if i else "")
    for a, counts in COUNTS.items()
    for j, n in enumerate(counts, 1)
    for i in range(n + 1)
]
START = re.compile(r"^([ABC]\.\d+(?:\.\d+)?)\b")
FONTS = {"Condensed", "Bold", "BoldItalic", "CondensedI"}


def serial(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def separate(src):
    import pymupdf as pdf

    assert digest(src.read_bytes()) == SOURCE
    book = pdf.open(src)
    assert book.page_count == 42
    docs = {}
    lines = {}
    section = None
    ignored = []
    for p in range(10, 41):
        page = book[p - 1]
        blocks = page.get_text(
            "dict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES
        )["blocks"]
        for b in blocks:
            for ln in b.get("lines", []):
                spans = ln["spans"]
                if not any(
                    s["font"].split("-")[-1] in FONTS and 9.4 <= s["size"] <= 9.6
                    for s in spans
                ):
                    continue
                row = [
                    (c, p, 1 if span["flags"] & 2 else 0)
                    for span in spans
                    for c in span["text"]
                ]
                text = "".join(t[0] for t in row)
                x, y = ln["bbox"][:2]
                m = START.match(text.strip())
                if m:
                    section = m[1]
                    assert section not in docs
                    docs[section] = []
                    lines[section] = []
                    row = row[len(text) - len(text.lstrip()) + len(section) :]
                elif section is None or min(abs(x - 107), abs(x - 113)) > 1.1:
                    ignored.append([p, round(x), round(y), len(text)])
                    continue
                docs[section].extend(row)
                docs[section].append((" ", p, 0))
                lines[section].append((p, round(x), round(y)))
    assert list(docs) == IDS, (list(set(IDS) - set(docs)), list(set(docs) - set(IDS)))
    raw, annotations = {}, {}
    for key, chars in docs.items():
        text = "".join(c for c, p, f in chars)
        skip = set()
        for m in re.finditer(r"\{[^{}]*\}", text):
            skip.update(range(*m.span()))
        selected = []
        for m in re.finditer(r"\S+", text):
            part = [j for j in range(*m.span()) if j not in skip]
            if not part:
                continue
            if selected:
                selected.append((" ", chars[part[0]][1], 0))
            selected.extend([chars[j] for j in part])
        s = "".join(z[0] for z in selected)
        raw[key] = s
        annotations[key] = dict(
            sha256=digest(s.encode()),
            length=len(s),
            lines=lines[key],
            fonts=[z[2] for z in selected],
            pages=[z[1] for z in selected],
        )
    return (
        raw,
        annotations,
        dict(
            hash=digest(serial(raw)),
            pages=len(book),
            ignored=ignored,
            tool=pdf.VersionBind,
            counts={
                k: [
                    len(v),
                    len(lines[k]),
                    sorted(set(annotations[k]["pages"])),
                    v.count("{"),
                    v.count("}"),
                    bool(re.search(r"[.)}\]]\s*$", v)),
                ]
                for k, v in raw.items()
            },
        ),
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("pdf", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    raw, ann, stats = separate(args.pdf)
    args.out.mkdir(exist_ok=False)
    for fname, x in [("plain", raw), ("layout", ann), ("summary", stats)]:
        with (args.out / (fname + ".json")).open("xb") as f:
            f.write(serial(x))
    print(
        stats["hash"],
        len(raw),
        sum(map(len, raw.values())),
        len(stats["ignored"]),
        stats["tool"],
    )
    print(
        "需复核末尾、长度或引文界",
        [
            (k, z[:2], z[3:])
            for k, z in stats["counts"].items()
            if z[3] or z[4] or not z[5] or z[0] < 80
        ],
    )
