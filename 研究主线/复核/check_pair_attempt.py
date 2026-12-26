"""核首轮文本与重排机会。无需模型。可用 --source 指向首次 HTML，--package 指向 emmeans_2.0.5.tar.gz。
给 --tokenizer 重做切片词位，给 --udpipe 及 --tokenizer 才完整重放本地提议。默认不重跑。
"""

import argparse
import gzip
import json
from itertools import combinations
from hashlib import sha256
from pathlib import Path
from collections import Counter
import tarfile

from pair_slots import reachable, ceiling

HERE = Path(__file__).resolve().parent
ROOT = HERE / "比较接收"
SEAL = "05e15a8c9e09464c80a23ef4de7bd629e72d396b27ebc9751e1d58e361bbeb7d"
ARCHIVE = "9d10dfee77a30f2bf711582a0dffb207ce198e1a988c2d7c83378053e99255ac"
DATA = "e6c77950442121f29b9071b14d994e6c60aef64a6fddc722a7897aade92c27e2"
DOC = "a4007617e551dffdb14f467f6275a4777656606482c39717dc426bc488a36582"


def read(path, digest=None):
    x = path.read_bytes()
    if digest:
        assert sha256(x).hexdigest() == digest, path
    return x


def unpack(name):
    x = read(ROOT / name)
    return gzip.decompress(x) if name.endswith(".gz") else x


def load(name):
    return json.loads(unpack(name))


def frozen():
    meta = json.loads(read(ROOT / "sealed.json", SEAL))
    for f, h in meta["files"].items():
        read(ROOT / f, h)
    for f, h in load("freeze.json")["files"].items():
        read(HERE / f, h)
    info = load("input.json")
    for key, f in (
        ("text", "text.json"),
        ("tokens", "tokens.json.gz"),
        ("records", "verify.json.gz"),
    ):
        assert sha256(unpack(f)).hexdigest() == info[key]
    assert info["text"] == load("开提交前.json")["text"]
    assert (
        info["article"]
        == load("开提交前.json")["article"]
        == load("article-source.json")["sha256"]
    )
    assert (
        sha256(unpack("local.json.gz")).hexdigest() == load("local-run.json")["sha256"]
    )
    assert sha256(unpack("deepseek.json")).hexdigest() == load("dsh-run.json")["hash"]
    return info


def provenance(info, source, package, tokenizer, udpipe):
    doc = load("text.json")
    tk = load("tokens.json.gz")
    rec = load("verify.json.gz")
    raw = None
    if package:
        read(package, ARCHIVE)
        with tarfile.open(package, "r:gz") as pkg:

            def blob(name, expected):
                b = pkg.extractfile("emmeans/" + name).read()
                assert sha256(b).hexdigest() == expected
                return b

            raw = blob("inst/doc/interactions.html", info["article"])
            assert blob("data/auto.noise.RData", DATA) == unpack(
                "数值复算/auto.noise.RData"
            )
            assert b"nearest half of a decibel" in blob("man/auto.noise.Rd", DOC)
    if source:
        raw = read(source, info["article"])
    if raw is not None:
        from prepare_pair_article import read_blocks

        rows = read_blocks(raw)
        end = len(rec["rows"])
        assert [list(x) for x in rows[:end]] == rec["rows"]
        assert rows[end][0] in ("p", "heading")
    if tokenizer:
        from tokenizers import Tokenizer
        from prepare_pair_article import prefix, TOK

        read(tokenizer, TOK)
        parts, idx, heads, ids, offsets = prefix(
            rec["rows"], Tokenizer.from_file(str(tokenizer))
        )
        assert (parts, idx, heads) == (doc["text"], rec["indices"], doc["headings"])
        assert ids == tk["ids"] and list(map(list, offsets)) == tk["offsets"]
    if udpipe:
        from propose_pair_readings import propose

        assert tokenizer
        rebuilt = propose(doc, udpipe, tokenizer)
        rebuilt["input"] = info["text"]
        assert json.dumps(
            rebuilt, ensure_ascii=False, separators=(",", ":")
        ).encode() == unpack("local.json.gz")


def intersects(x, y):
    return max(x[0], y[0]) < min(x[1], y[1])


def paired_choices(keep, pools, cs):
    """只核筛掉同组来源的结构性影响。没有把首选地址当成真值。"""
    eligible = set(keep)
    assert all(pools[i] for i in keep)
    assert all(v["at"][0] != i for i in keep for v in pools[i])
    assert sum(len(pools[i]) for i in keep) == 4753
    first = {i: pools[i][0]["at"] for i in keep}
    expected = {i for i in keep if first[i][0] in eligible}
    assert len(expected) == 62
    changes = Counter()
    replaced = Counter()
    mutual = []
    observed = set()
    for rank, row in enumerate(cs, 1):
        pair = row["pair"]
        switches = 0
        for i, selected in zip(pair, row["first"], strict=True):
            # 只从逐处存档复原预定的组合规则，不调用生成器。
            valid = next((v["at"] for v in pools[i] if v["at"][0] not in pair), None)
            assert selected == valid
            assert (first[i] != selected) == (first[i][0] in pair)
            other = pair[1] if pair[0] == i else pair[0]
            assert (i, other) not in observed
            observed.add((i, other))
            if first[i] != selected:
                switches += 1
                replaced[i] += 1
        changes[switches] += 1
        if switches == 2:
            mutual.append((rank, tuple(pair)))
    assert len(observed) == len(keep) * (len(keep) - 1) == 4290
    assert replaced == Counter(expected)
    assert changes == {0: 2090, 1: 48, 2: 7}
    assert 2 * changes[0] + changes[1] == 4228
    assert mutual == [
        (11, (52, 53)),
        (17, (33, 35)),
        (134, (68, 69)),
        (366, (39, 40)),
        (871, (41, 42)),
        (1386, (13, 19)),
        (1839, (14, 17)),
    ]
    print(
        "合组后首选地址不动 4228/4290。首选来自组内另一句时保留 0/62。双方都换", mutual
    )


def check():
    doc = load("text.json")
    ps = doc["text"]
    text = "\n".join(ps)
    rec = load("verify.json.gz")
    tk = load("tokens.json.gz")
    assert (
        len(ps) == 32
        and len(text) == 5374
        and len(tk["ids"]) == len(tk["offsets"]) == 1103
    )
    assert [rec["rows"][i][1] for i in rec["indices"]] == ps
    assert tk["starts"] == [sum(len(s) + 1 for s in ps[:k]) for k in range(len(ps))]
    assert doc["headings"] == [0, 2, 9, 20, 28]
    for a, b, t in [
        (233, 235, "marginal means"),
        (261, 264, "would thus conclude"),
        (368, 371, "The following plot"),
        (388, 390, "not always"),
        (430, 432, "only one"),
        (449, 452, "separately for each"),
        (1048, 1050, "greater than"),
        (1056, 1061, "Both quadratic trends are negative"),
        (1072, 1076, "more pronounced downward curvature"),
    ]:
        assert text[tk["offsets"][a][0] : tk["offsets"][b - 1][1]].strip() == t
    obj = load("local.json.gz")
    fs = obj["frames"]
    cs = obj["candidates"]
    pools = obj["sources"]
    assert (len(obj["parts"]), len(fs), sum(map(len, pools)), len(cs)) == (
        60,
        71,
        5106,
        2145,
    )
    assert obj["input"] == load("input.json")["text"]
    assert all(cs[i]["key"] < cs[i + 1]["key"] for i in range(len(cs) - 1))
    keep = [
        i
        for i, f in enumerate(fs)
        if not f["heading"] and (f["words"] or f["nums"] or f["pointers"])
    ]
    assert len(keep) == 66 and sorted(tuple(c["pair"]) for c in cs) == list(
        combinations(keep, 2)
    )
    paired_choices(keep, pools, cs)
    assert all(
        0 <= a < b <= len(text) for f in fs for z in f["fields"].values() for a, b in z
    )
    assert Counter(c["status"] for c in cs[:24]) == {
        "late": 17,
        "specific-or-unclear": 7,
    }
    assert obj["blocks"] == [] and reachable(cs) == ([0, 1, 2], [])
    assert all(
        obj["ranks"][k] == [0, 1, 2]
        for k in ("text", "log", "square", "sentence", "jaccard")
    )
    assert obj["ranks"]["words"] == [133, 349, 866] and obj["ranks"]["near"] == [
        528,
        417,
        377,
    ]
    assert [cs[k]["pair"] for k in range(3)] == [[48, 59], [27, 35], [35, 48]]
    assert [[fs[i]["p"] for i in cs[k]["pair"]] for k in range(3)] == [
        [21, 26],
        [16, 18],
        [18, 21],
    ]
    assert all(c["key"][:2] == [-7, 0] for c in cs[:3])
    book = load("开提交前.json")
    uses = book["uses"]
    pos = [
        [i for i, f in enumerate(fs) if intersects(f["span"], u["target"])]
        for u in uses
    ]
    assert pos == [[19], [22], [29]]
    assert all(fs[i]["p"] == u["p"] for [i], u in zip(pos, uses, strict=True))
    matches = {}
    hits = []
    for z, (x, y) in enumerate(combinations(range(3), 2)):
        assert book["pairs"][z] == [uses[x]["id"], uses[y]["id"]]
        for k, c in enumerate(cs):
            if c["pair"] == [pos[x][0], pos[y][0]]:
                matches[k] = [z]
                hits.append(k + 1)
    assert hits == [1001, 533, 514] and ceiling(cs, matches) == (0, 0)
    assert not any(set(m) & set(matches) for m in obj["ranks"].values())
    assert [
        sum(d["key"][:2] < cs[k - 1]["key"][:2] for d in cs) for k in [*hits, 134]
    ] == [866, 349, 349, 120]
    assert [
        sum(any(fs[j]["p"] in range(3, 9) for j in c["pair"]) for c in cs[: k - 1])
        for k in [*hits, 134]
    ] == [82, 51, 51, 0]
    assert [text[slice(*r)] for r in fs[59]["refs"]] == ["tables"]
    assert [text[slice(*r)] for r in fs[35]["unresolved"]] == ["Not"]
    assert not any(fs[j]["p"] in range(3, 9) for c in cs[:24] for j in c["pair"])

    def witness(k, t):
        return [
            n + 1
            for n, c in enumerate(cs)
            for who, s in zip(c["pair"], c["first"], strict=True)
            if who == k and s and s[0] == t
        ]

    assert len(witness(69, 68)) == len(witness(68, 69)) == 64
    assert witness(69, 68)[0] == 149 and witness(68, 69)[0] == 132
    assert not witness(19, 17) and not witness(22, 20)
    assert not any(k in c["pair"] for k in (19, 22, 29, 68, 69) for c in cs[:24])

    def source(i, evidence):
        return [
            (k + 1, v["at"])
            for k, v in enumerate(pools[i])
            if any(
                intersects(fs[v["at"][0]]["heads"][v["at"][1]]["span"], span)
                for span in evidence
            )
        ]

    anchors = [source(i, u["evidence"]) for [i], u in zip(pos, uses, strict=True)]
    assert anchors == [
        [(69, [17, 2]), (70, [17, 1]), (71, [17, 0]), (72, [18, 0])],
        [],
        [(1, [28, 0])],
    ]
    assert [x["at"] for x in pools[22] if fs[x["at"][0]]["p"] == 13] == [[21, 0]]
    assert text[slice(*fs[21]["heads"][0]["span"])] == "analyses"
    assert not any(v["at"][0] == 20 for v in pools[22])
    assert any(h["span"] == [1098, 1103] for h in fs[20]["heads"])
    assert fs[22]["fields"]["other"] == [] and fs[29]["stance"][0][0] == "scope?"
    assert text[slice(*fs[29]["stance"][0][1])] == "not"
    assert [x["at"] for x in pools[69][:2]] == [[68, 2], [68, 0]]
    assert [x["at"] for x in pools[68][:2]] == [[69, 0], [69, 1]]
    assert cs[133]["pair"] == [68, 69] and cs[133]["first"] == [[33, 3], [33, 2]]
    assert not any(h["span"] == [5086, 5093] for h in fs[68]["heads"])
    assert not any(h["span"] == [5153, 5161] for h in fs[69]["heads"])
    for c in cs:
        for kind in ("first", "switch"):
            assert not any(item and item[0] in c["pair"] for item in (c[kind] or []))
    print("32 段，1103 枚，60 句，71 片段，66 个可配，2145 组。AB AC BC 首次名次", hits)
    print(
        "直接来源原词的初始名次",
        anchors,
        "前三可动 0。前 24 项首次停止理由",
        Counter(c["status"] for c in cs[:24]),
    )
    print(
        "第 134 名",
        cs[133]["pair"],
        "两处单查首选",
        pools[68][0]["at"],
        pools[69][0]["at"],
        "合查",
        cs[133]["first"],
    )

    sub = load("deepseek.json")
    count = 0
    assert len(sub) == 3
    refs = []
    for item in sub:
        spans = []
        assert len(item["uses"]) == 2
        for group in ("sources", "uses"):
            for row in item[group]:
                p, q = row["p"], row["quote"]
                assert 0 <= p < len(ps) and ps[p].count(q) == 1 and q
                start = tk["starts"][p] + ps[p].index(q)
                count += 1
                if group == "uses":
                    spans.append([start, start + len(q)])
                    assert all(0 <= k < len(item["sources"]) for k in row["source_ids"])
        refs.append(
            [[u["id"] for u in uses if intersects(span, u["target"])] for span in spans]
        )
    assert count == 24 and refs == [[["B"], []], [[], []], [[], ["C"]]]
    assert [[v["p"] for v in it["uses"]] for it in sub] == [
        [14, 18],
        [31, 31],
        [15, 17],
    ]
    assert (
        sub[1]["uses"][0]["source_ids"]
        == sub[1]["uses"][1]["source_ids"]
        == [0, 1, 2, 3, 4]
    )
    assert 18 in [sub[2]["sources"][i]["p"] for i in sub[2]["uses"][1]["source_ids"]]
    print("DeepSeek 引句 24 处唯一，按原组保留接收对应", refs)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "package", "tokenizer", "udpipe"):
        ap.add_argument("--" + name, type=Path)
    provenance(frozen(), **vars(ap.parse_args()))
    check()
