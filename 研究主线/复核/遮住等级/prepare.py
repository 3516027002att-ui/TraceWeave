"""只交两侧有限词列。答案、页号、原序和长文不送到执行目录。"""

from pathlib import Path
import re, sys, json, unicodedata, random, argparse, hashlib

HERE = Path(__file__).resolve().parent
P = HERE.parent / "评估报告"
sys.path.insert(0, str(P))
import pymupdf
from check_marks import WORDS, load, sha, separate
from check_context import FILES

PHRASES = set(WORDS) | {
    "medium to high confidence",
    "medium to very high confidence",
    "likely or very likely",
}
GRADE = re.compile(
    r"(?<![a-z])(?:"
    + "|".join(map(re.escape, sorted(PHRASES, key=lambda t: (-len(t), t))))
    + r")(?![a-z])",
    re.I | re.A,
)
TOKEN = re.compile("[a-z]+|[0-9]+", re.I | re.A)


def docs(folder):
    spm, _, _ = separate(folder / "SPM.pdf")
    yield "t", spm
    for code, name in [("a", "LongerReport"), ("b", "WGI")]:
        f = folder / (name + ".pdf")
        assert sha(f) == FILES[name]
        with pymupdf.open(f) as d:
            yield (
                code,
                {
                    str(i + 1): " ".join(
                        unicodedata.normalize("NFKC", page.get_text())
                        .replace(chr(7), " ")
                        .split()
                    )
                    for i, page in enumerate(d)
                },
            )


def extract(data):
    rows = []
    for key, s in data.items():
        marks = list(GRADE.finditer(s))
        for i, m in enumerate(marks):
            lo = marks[i - 1].end() if i else 0
            hi = marks[i + 1].start() if i + 1 < len(marks) else len(s)
            u = TOKEN.findall(s[lo : m.start()].lower())[-12:]
            v = TOKEN.findall(s[m.end() : hi].lower())[:12]
            rows.append((key, m.start(), m.end(), m[0].lower(), u, v))
    return rows


def encode(d):
    return json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode()


def assemble(folder):
    keys = {}
    package = {}
    rnd = random.Random(20261222)
    info = {}
    for code, data in docs(folder):
        rows = extract(data)
        if code == "t":
            assert [list(r[:3]) for r in rows] == [
                a[:3] for a in load(P / "首轮核对.json")["marks"]["whole"]
            ]
        rnd.shuffle(rows)
        package[code] = {}
        for i, (page, start, end, term, left, right) in enumerate(rows):
            addr = code + str(i)
            keys[addr] = [page, start, end, term]
            package[code][addr] = [left, right]
        info[code] = dict(
            n=len(rows), units=len(data), raw=hashlib.sha256(encode(data)).hexdigest()
        )
    info.update(
        public=hashlib.sha256(encode(package)).hexdigest(),
        answers=hashlib.sha256(encode(keys)).hexdigest(),
    )
    return package, keys, info


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--dir", type=Path)
    p.add_argument("--receipt", type=Path)
    a = p.parse_args()
    public, keys, metadata = assemble(a.folder)
    if a.dir:
        with (a.dir / "words.json").open("xb") as f:
            f.write(encode(public))
    if a.receipt:
        with a.receipt.open("x", encoding="utf8", newline="\n") as f:
            json.dump(metadata, f, indent=1)
    print(metadata)
