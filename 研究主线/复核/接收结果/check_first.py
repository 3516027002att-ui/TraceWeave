"""独立核对正文首轮的提议、可入围上限、词位和第4块内积。默认不接触权重。"""

from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path
import gzip
import json
import math
import tarfile
import tempfile

import numpy as np
import propose as p

H = Path(__file__).resolve().parent
STORED = H / "首轮"


def read_json(path):
    b = path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix == ".gz" else b)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_hashes():
    for root, manifest in [(H, "freeze.json"), (STORED, "sealed.json")]:
        for f, h in read_json(root / manifest)["files"].items():
            assert digest(root / f) == h, f
    r = read_json(H / "核验登记.json")
    assert r["register"] == digest(H / "开提交前.md")
    assert r["first"] == digest(H / "freeze.json")
    assert (
        r["local"]
        == sha256(gzip.decompress((STORED / "local.json.gz").read_bytes())).hexdigest()
    )
    assert r["request"] == digest(STORED / "request.json") and r["white"] == digest(
        STORED / "reading.json"
    )
    inp = read_json(STORED / "input.json")
    assert inp["text"] == digest(STORED / "text.json")
    for name, k in [("tokens", "tokens"), ("verify", "records")]:
        assert (
            inp[k]
            == sha256(
                gzip.decompress((STORED / (name + ".json.gz")).read_bytes())
            ).hexdigest()
        )


def check_archive(package, tok, ud):
    from prepare_pair_article import prepare
    from propose_two_uses import UD

    assert digest(ud) == UD
    meta = read_json(H / "freeze.json")
    assert digest(package) == meta["package"]
    with tarfile.open(package) as t:
        doc = t.extractfile(meta["member"]).read()
        assert sha256(doc).hexdigest() == read_json(STORED / "input.json")["article"]
        lines = t.extractfile("WeightIt/R/weightitMSM.R").read().decode().splitlines()
        assert 'obj <- do.call("weightit.fit", A_i)' in lines[542]
        assert 'w_i <- obj[["weights"]]' in lines[547]
        assert "w.list[i] <- list(w_i)" in lines[550]
        assert 'Reduce("*", w.list, init = 1)' in lines[646]
        assert 'Reduce("*", clear_null(sw.list), init = w)' in lines[651]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "m.html").write_bytes(doc)
        prepare(root / "m.html", tok, root / "replay")
        assert read_json(root / "replay" / "input.json") == read_json(
            STORED / "input.json"
        )
        res, req = p.evaluate(read_json(STORED / "text.json"), ud, tok)
        p.add_sides(res)
        orig = read_json(STORED / "local.json.gz")
        res["methods"] = {m: p.choose(res, m) for m in orig["methods"]}
        assert json.loads(json.dumps(res)) == orig and req == read_json(
            STORED / "request.json"
        )
    print("原件、源码、词位和提议重放通过")


def locate():
    doc = read_json(STORED / "text.json")
    tokens = read_json(STORED / "tokens.json.gz")
    check = read_json(STORED / "verify.json.gz")
    t = doc["text"]
    assert [check["rows"][j][1] for j in check["indices"]] == t
    assert [j for j, a in enumerate(check["rows"]) if a[0] not in ("heading", "p")] == [
        3,
        4,
        5,
        6,
    ]
    assert all(check["rows"][j][1].startswith("vignette(") for j in [3, 4, 5, 6])
    text = "\n".join(t)
    assert len(t) == 11 and len(text) == 5119 and len(tokens["ids"]) == 1292

    def span(i, j):
        assert 0 <= i < j <= len(text)
        indices = [a for a, (u, v) in enumerate(tokens["offsets"]) if v > i and u < j]
        assert indices == list(range(indices[0], indices[-1] + 1))
        return [indices[0], indices[-1] + 1]

    result = []
    for q, row in enumerate(read_json(STORED / "submission.json")):
        for item in row["sources"] + [row["use"]] + row["conditions"]:
            k, s = item["p"], item["quote"]
            assert t[k].count(s) == 1, (k, s)
            z = tokens["starts"][k] + t[k].index(s)
            assert text[z : z + len(s)] == s
            result.append([q, k, z, z + len(s), *span(z, z + len(s))])

    def walk(a):
        if isinstance(a, list):
            for y in a:
                yield from walk(y)
        elif isinstance(a, dict):
            if set(a) == {"c", "t"}:
                assert span(*a["c"]) == a["t"]
                yield 1
            else:
                for y in a.values():
                    yield from walk(y)

    local = read_json(STORED / "local.json.gz")
    print("直读引文及程序位置", len(result), sum(walk(local["actions"])), result)
    return local, tokens


def numbers(a, tokens):
    req = read_json(STORED / "request.json")
    assert tokens["ids"] == req["ids"]
    k = np.load(STORED / "k.npy", allow_pickle=False)
    q = np.load(STORED / "q.npy", allow_pickle=False)
    data = read_json(STORED / "reading.json")
    meta = data["meta"]
    assert digest(H / "read_keys.py") == meta["program_sha256"]
    assert digest(STORED / "request.json") == meta["request_sha256"]
    assert digest(H.parent / "four_readers.py") == meta["original_sha256"]
    import four_readers as base

    assert meta["weight_file_sha256"] == base.HASH["qwen"]
    assert meta["request_token_count"] == len(req["ids"]) == 1292
    assert k.shape == (10, 2, 256) and q.shape == (4, 8, 256)
    assert {i for i in data["q_pos"]} == {r[j] for r in req["rows"] for j in ("s", "r")}
    assert set(data["k_pos"]) == {i for r in req["rows"] for _, i in r["keys"]}
    assert (
        k.dtype == q.dtype == np.float32
        and np.isfinite(k).all()
        and np.isfinite(q).all()
    )
    # 另把源读数算两次再相减。按组展开查询与键，按实数近似核10个分数。
    K = k.astype(float).repeat(4, axis=1)
    scores = np.einsum("nhd,mhd->nm", q.astype(float), K) / 128.0
    read = {}
    for r in req["rows"]:
        b = r["row"]
        assert b in a["active"]
        points = a["rows"][b]["points"]
        assert [r["s"], r["r"]] == [points[0], points[-1]]
        for source, i in r["keys"]:
            assert (
                source in a["rows"][b]["readable"]
                and i == a["actions"][source]["predicate"]["t"][1] - 1
            )
            assert 0 <= i < r["s"] < r["r"] < len(req["ids"])
            v, u = [data["q_pos"].index(r[j]) for j in ("r", "s")]
            j = data["k_pos"].index(i)
            read[b, source] = float(scores[v, j] - scores[u, j])
    assert len(read) == len(data["scores"]) == 10
    for item in data["scores"]:
        assert math.isclose(
            read[item["row"], item["source"]], item["score"], abs_tol=1e-12
        )
    return read


def selection(a, rd):
    assert len(a["actions"]) == 69 and a["overflow"] == 0
    assert len(a["groups"]) == 242 and sum(int(v["swap"]) for v in a["rows"]) == 38
    assert sum(s[1] for v in a["rows"] for s in v["scan"]) == 352
    assert all(
        len(r["pool"]) <= 8 and all(scan[1] <= 8 for scan in r["scan"])
        for r in a["rows"]
    )
    groups = {(g["late"], g["early"]): i for i, g in enumerate(a["groups"])}
    fixed = []
    choices = {}
    for row in a["rows"]:
        j = row["row"]
        if row["pool"]:
            fixed.append(groups[j, row["pool"][0]])
        if row["swap"]:
            choices[j] = [groups[j, i] for i in row["readable"]]
        elif len(row["pool"]) > 1:
            fixed.append(groups[j, row["pool"][1]])
    # 对每个候选直接安排最少对手。另核去除该行可否改变名单。
    assert len(fixed) + len(choices) == 125
    possible = set()
    change = []
    for x, values in choices.items():
        screens = []
        for v in values:
            winners = sorted(
                fixed + [max(pool) for j, pool in choices.items() if x != j] + [v]
            )[:3]
            possible.update(winners)
            screens.append(tuple(winners))
        if len(set(screens)) > 1:
            change.append(x)
    assert change == a["active"] == [22, 37]
    assert sorted(possible) == a["possible"] == list(range(5))
    for name, old in a["methods"].items():
        assert json.loads(json.dumps(p.choose(a, name))) == old
    actual = p.choose(a, "white", rd)
    assert actual["second"][22] == 14 and actual["second"][37] == 24
    assert actual["first3"] == [1, 2, 4]
    assert a["methods"]["text"]["first3"] == [0, 1, 2]
    assert [groups[x] for x in [(18, 17), (23, 22), (14, 12), (14, 13), (13, 12)]] == [
        38,
        46,
        20,
        64,
        77,
    ]
    for w in [22, 37]:
        row = a["rows"][w]
        for name in ("log", "square", "different", "overlap", "sentence", "text"):
            assert a["methods"][name]["second"][str(w)] in row["pool"]
    print(
        "各法候选",
        {k: v["first3"] for k, v in a["methods"].items()},
        "white",
        actual["first3"],
    )
    print("可动行、可入围组、读数数", change, sorted(possible), len(rd))
    return actual


if __name__ == "__main__":
    assert __debug__
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--archive", nargs=3, type=Path, metavar=("PACKAGE", "TOKENIZER", "UDPIPE")
    )
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    check_hashes()
    a, t = locate()
    actual = selection(a, numbers(a, t))
    if args.out:
        p.write_json(args.out, actual)
    if args.archive:
        check_archive(*args.archive)
