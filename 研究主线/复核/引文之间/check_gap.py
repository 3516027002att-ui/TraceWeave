"""独立检查已交引文是否锁定作者承诺。改动原文一枚 token，不重跑任何提议器。"""

import argparse
from pathlib import Path
from hashlib import sha256
import json
import gzip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "未见方法"


def read(path):
    a = path.read_bytes()
    return json.loads(gzip.decompress(a) if path.suffix == ".gz" else a)


def check(tok):
    docs = read(ROOT / "核对.json")
    count = 0
    for k in "abcd":
        z = ROOT / k
        inp = read(z / "text.json")["text"]
        sub = read(z / "submission.json")
        src = read(z / "tokens.json.gz")
        txt = "\n".join(inp)
        spans = docs[k]["quotes"]
        for j, role, p, a, b, u, v in spans:
            items = sub[j][role]
            items = [items] if role == "use" else items
            assert any(x["p"] == p and x["quote"] == txt[a:b] for x in items)
            assert inp[p].count(txt[a:b]) == 1
            count += 1
        for idx in range(len(sub)):
            groups = [x for x in spans if x[0] == idx]
            x = next(x for x in groups if x[1] == "sources")
            y = next(x for x in groups if x[1] == "use")
            if x[2] != y[2]:
                continue
            gap = txt[x[4] : y[3]]
            print(k, idx + 1, repr(gap))
        if k != "c":
            continue
        gapset = set(range(1100, 1109))
        assert all(not gapset.intersection(range(u, v)) for *_, u, v in spans)
        assert len(spans) == 10 and len(src["ids"]) == 1225
        a, b = src["offsets"][1104]
        assert txt[a:b] == " partly"
        assert "部分因此" in sub[0]["commitment"]
        assert (
            txt[src["offsets"][1100][0] : src["offsets"][1108][1]]
            == ", and that, partly as a consequence,"
        )
        addr = []
        for sent in read(z / "local.json.gz")["parts"]:
            if sent["p"] != 20:
                continue
            for h, j, lemma, pos, head, rel in sent["words"]:
                i = src["starts"][20] + h
                if (
                    src["offsets"][1100][0] <= i < src["offsets"][1108][1]
                    and pos == "ADV"
                ):
                    addr.append((i, inp[20][h:j]))
        assert addr == [(a + 1, "partly")]
        r = read(z / "reading.json")
        assert max(r["k_pos"] + r["q_pos"]) == 961 < 1104
        edited = txt[:a] + " solely" + txt[b:]
        assert len(edited) == len(txt) and txt.count(" partly as a consequence") == 1
        for i, role, p, h, j, u, v in spans:
            assert txt[h:j] == edited[h:j]
            assert edited.split("\n")[p].count(edited[h:j]) == 1
        if tok:
            from tokenizers import Tokenizer
            from sys import path

            path.insert(0, str(HERE.parent))
            from prepare_pair_article import TOK

            assert sha256(tok.read_bytes()).hexdigest() == TOK
            t = Tokenizer.from_file(str(tok))
            orig = t.encode(txt, add_special_tokens=False)
            alt = t.encode(edited, add_special_tokens=False)
            assert orig.ids == src["ids"]
            assert orig.offsets == alt.offsets == list(map(tuple, src["offsets"]))
            diffs = [
                j
                for j, (u, v) in enumerate(zip(orig.ids, alt.ids, strict=True))
                if u != v
            ]
            assert diffs == [1104]
            print("原/改 token", orig.ids[1104], alt.ids[1104])
        print(
            "差异地址",
            a,
            b,
            "原文摘要",
            sha256(txt.encode()).hexdigest(),
            "改文摘要",
            sha256(edited.encode()).hexdigest(),
        )
    assert count == 36


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=Path)
    assert __debug__
    check(p.parse_args().tokenizer)
