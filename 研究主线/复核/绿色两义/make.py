"""从 IPCC WGI 原稿复原全部对照和提问，不读几何真值。"""

from pathlib import Path
from itertools import product
import json, argparse, re, hashlib, unicodedata
import pymupdf

HERE = Path(__file__).resolve().parent
BITS = list(product(range(2), repeat=3))


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def excerpt(f):
    assert (
        sha(f.read_bytes())
        == "37c9fa760757524c8d69630a89cecab9ebcacb66786970a3439da0619875e446"
    )
    with pymupdf.open(f) as doc:
        s = " ".join(
            unicodedata.normalize("NFKC", doc[10].get_text())
            .replace(chr(7), " ")
            .split()
        )
    a, b = s.index("Panel (b)"), s.index("For all regions,")
    return s[a:b].strip()


def questions(raw):
    out = []
    for g, (rev, ren, colors) in enumerate(BITS):
        names = "cb" if ren else "bc"
        for bits in BITS:
            it = iter(bits)
            original = re.sub(
                r"\b(increase|decrease)\b",
                lambda m: ("decrease", "increase")[next(it)],
                raw,
            )
            assert next(it, None) is None
            b, c = original.split(" Panel (c) ")
            assert b.count("(b)") == 1
            b = b.replace("(b)", f"({names[0]})")
            if colors:
                c = c.replace("Yellow hexagons", "Green hexagons").replace(
                    "green hexagons", "yellow hexagons"
                )
            c = f"Panel ({names[1]}) " + c
            body = (c + " " + b) if rev else b + " " + c
            if (rev, ren, colors, bits) == (0, 0, 0, (1, 1, 0)):
                assert body == raw
            prompts = []
            for who in [
                (f"panel ({names[0]})", f"panel ({names[1]})"),
                ("heavy precipitation", "agricultural and ecological drought"),
            ]:
                for topic, color in [
                    (0, "green"),
                    (1, "green"),
                    (1, "yellow"),
                    (0, "yellow"),
                ]:
                    prompts.append(
                        body
                        + f"\nAccording to the text, for {who[topic]}, {color} hexagons indicate an observed"
                    )
            out.append(
                dict(
                    id=str(g) + "".join(str(v) for v in bits),
                    body=body,
                    prompts=prompts,
                )
            )
    assert len({x for r in out for x in r["prompts"]}) == 512
    return out


def make(src):
    return json.dumps(
        questions(excerpt(src / "WGI.pdf")), ensure_ascii=False, indent=1
    ).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--create", action="store_true")
    a = p.parse_args()
    data = make(a.source)
    path = HERE / "inputs.json"
    if a.create:
        with path.open("xb") as f:
            f.write(data)
    assert path.read_bytes() == data
    print(len(data), sha(data))
