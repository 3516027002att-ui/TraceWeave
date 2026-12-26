"""在新材料上按固定程序分离词号、顺序和核验等级。不给执行方原词、等级、文档名或页号。"""

from pathlib import Path
from collections import Counter
import argparse, sys, unicodedata, hashlib, json, random
import pymupdf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "遮住等级"))
from prepare import docs, extract, TOKEN, sha, encode

NEW = {
    "q": (
        "WGII_SPM.pdf",
        "dde489125987b9d743b7df0849f7c90b497f81f3c4703c64cd6061a84693f9e5",
        34,
    ),
    "z": (
        "WGII_TS.pdf",
        "63acfc4e7ec4f4189512584a3f51fa9e434b608d8b233f76af71e3feb1a33f71",
        84,
    ),
}


def reports(src):
    for code, (f, h, n) in NEW.items():
        assert sha(src / f) == h
        with pymupdf.open(src / f) as d:
            assert len(d) == n
            yield (
                code,
                {
                    str(i + 1): " ".join(
                        unicodedata.normalize("NFKC", p.get_text())
                        .replace(chr(7), " ")
                        .split()
                    )
                    for i, p in enumerate(d)
                },
            )
    for code, data in docs(src):
        if code in ("a", "t"):
            yield code, data


def build(src):
    rng = random.Random(2212222)
    data = dict(reports(src))
    terms = sorted(
        {
            w
            for content in data.values()
            for t in content.values()
            for w in TOKEN.findall(t.lower())
        }
    )
    rng.shuffle(terms)
    vocab = {v: i for i, v in enumerate(terms)}

    def ids(seq):
        return [vocab[t] for t in seq]

    truth = {}
    public = {}
    manifest = {}
    for code, content in data.items():
        allrows = extract(content)
        tags = [code + str(i) for i in range(len(allrows))]
        rng.shuffle(tags)
        nearby = {}
        gaps = {}
        prev = None
        units = Counter()
        short = 0
        for key, (sect, i, j, w, l, r) in zip(tags, allrows, strict=True):
            truth[key] = (sect, i, j, w)
            nearby[key] = [ids(l), ids(r)]
            units[sect] += 1
            if prev and prev[0] == sect:
                word = ids(TOKEN.findall(content[sect][prev[1] : i].lower()))
                if len(word) >= 8:
                    gaps[prev[2]] = [key, word]
                else:
                    short += 1
            prev = (sect, j, key)
        assert len(gaps) + len(units) + short == len(tags)
        public[code] = {
            "loc": dict(sorted(nearby.items())),
            "gap": dict(sorted(gaps.items())),
        }
        manifest[code] = dict(
            text=hashlib.sha256(encode(content)).hexdigest(),
            units=len(content),
            with_grades=len(units),
            grades=len(tags),
            gaps=len(gaps),
            short=short,
        )
    manifest.update(
        words=hashlib.sha256(encode(public)).hexdigest(),
        gold=hashlib.sha256(encode(truth)).hexdigest(),
    )
    return public, truth, manifest, data


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--dir", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    public, truth, meta, data = build(a.folder)
    if a.dir:
        with (a.dir / "numbers.json").open("xb") as f:
            f.write(encode(public))
    if a.out:
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(meta, f, indent=1)
    print(meta)
