"""从存档复核四份正文及其句法程序、全部直读引文与四层候选。--packages 另核原件。"""

from pathlib import Path
from hashlib import sha256
import argparse
import gzip
import json
import sys
import tarfile
import numpy as np

ROOT = Path(__file__).resolve().parent
COMMON = ROOT.parent
N = COMMON / "接收结果"
sys.path.insert(0, str(N))
sys.path.insert(0, str(COMMON / "结果归属"))
sys.path.insert(0, str(COMMON))
import propose as p
from check_pairs import read, every_output
from prepare_pair_article import read_blocks
from prepare import PKGS
from four_readers import HASH


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def meta(f):
    r = read(f)
    assert (r["exit"], r["provider"], r["model"], r["endpoint"]) == (
        0,
        "opencode-free",
        "deepseek-v4.1-flash",
        "https://opencode.ai/inference/go/v1",
    )


def bundle(i):
    base = ROOT / i
    inputs = read(base / "input.json")
    assert digest(base / "text.json") == inputs["text"]
    for tag, field in [("tokens", "tokens"), ("verify", "records")]:
        assert (
            sha256(
                gzip.decompress((base / (tag + ".json.gz")).read_bytes())
            ).hexdigest()
            == inputs[field]
        )
    toks = read(base / "tokens.json.gz")
    text = read(base / "text.json")["text"]
    proof = read(base / "verify.json.gz")
    assert text == [proof["rows"][j][1] for j in proof["indices"]]
    assert len("\n".join(text)) == inputs["chars"]
    record_count = len(proof["rows"]) - len(text)
    spans = []
    for j, r in enumerate(read(base / "submission.json")):
        for role in ["sources", "use", "conditions"]:
            for x in [r[role]] if role == "use" else r[role]:
                ix = x["p"]
                quote = x["quote"]
                t = text[ix]
                assert t.count(quote) == 1
                a = toks["starts"][ix] + t.index(quote)
                b = a + len(quote)
                assert "\n".join(text)[a:b] == quote
                ids = [
                    k for k, (x0, x1) in enumerate(toks["offsets"]) if x1 > a and x0 < b
                ]
                assert ids == list(range(min(ids), max(ids) + 1))
                spans.append([j, role, ix, a, b, min(ids), max(ids) + 1])
    a = read(base / "local.json.gz")
    stats = read(base / "stats.json")
    assert (stats["nodes"], stats["pairs"], stats["rows"], stats["overflow"]) == (
        len(a["actions"]),
        len(a["groups"]),
        len(a["active"]),
        0,
    )
    for m, x in a["methods"].items():
        assert json.loads(json.dumps(p.choose(a, m))) == x
    possible = every_output(a)
    req = read(base / "request.json")
    assert req["ids"] == toks["ids"] and len(req["ids"]) == inputs["pieces"]
    obs = read(base / "reading.json")
    m = obs["meta"]
    assert m["request_sha256"] == digest(base / "request.json")
    assert m["program_sha256"] == digest(N / "read_keys.py")
    assert m["original_sha256"] == digest(COMMON / "four_readers.py")
    assert m["weight_file_sha256"] == HASH["qwen"]
    assert m["request_token_count"] == inputs["pieces"]
    assert m["peak_working_set_bytes"] <= 650 * 2**20 and m["min_available_mib"] >= 400
    q, k = [np.load(base / (s + ".npy"), allow_pickle=False) for s in ("q", "k")]
    assert q.shape == (len(obs["q_pos"]), 8, 256) and k.shape == (
        len(obs["k_pos"]),
        2,
        256,
    )
    assert set(obs["q_pos"]) == {r[j] for r in req["rows"] for j in ["s", "r"]}
    assert set(obs["k_pos"]) == {loc for r in req["rows"] for _, loc in r["keys"]}
    scores = {}
    for r in req["rows"]:
        j = r["row"]
        assert j in a["active"] and [r["s"], r["r"]] == [
            a["rows"][j]["points"][x] for x in (0, -1)
        ]
        for source, idx in r["keys"]:
            assert (
                source in a["rows"][j]["readable"]
                and a["actions"][source]["predicate"]["t"][1] - 1
                == idx
                < r["s"]
                < r["r"]
            )

            def score(pos):
                left = q[obs["q_pos"].index(pos)].astype(float)
                right = k[obs["k_pos"].index(idx)].astype(float)
                return sum(float(left[h] @ right[h // 4]) for h in range(8)) / 128

            scores[(j, source)] = score(r["r"]) - score(r["s"])
    assert len(obs["scores"]) == len(scores)
    for x in obs["scores"]:
        assert abs(scores[x["row"], x["source"]] - x["score"]) < 1e-11
    ans = p.choose(a, "white", scores)["first3"]
    assert tuple(ans) in possible
    lists = {m: v["first3"] for m, v in a["methods"].items()}
    extra = sorted(set(ans) - set(sum(lists.values(), [])))
    same = [m for m, v in lists.items() if v == ans]
    print(i, record_count, len(spans), len(scores), ans, same, extra)
    return dict(
        quotes=spans,
        methods=lists,
        white=ans,
        options=sorted(map(list, possible)),
        unique=extra,
        score_count=len(scores),
    )


def trace(pkg):
    labels = iter("abcd")
    for stem, (digest_, items) in PKGS.items():
        path = pkg / (stem + ".tar.gz")
        assert digest(path) == digest_
        with tarfile.open(path) as t:
            for html, d in items.items():
                label = next(labels)
                path = stem.split("_")[0] + "/inst/doc/" + html
                raw = t.extractfile(path + ".html").read()
                assert (
                    sha256(raw).hexdigest()
                    == d
                    == read(ROOT / label / "input.json")["article"]
                )
                r = read(ROOT / label / "verify.json.gz")["rows"]
                assert [list(x) for x in read_blocks(raw)[: len(r)]] == r
                src = t.extractfile(path + ".Rmd").read().decode().splitlines()
                if label == "b":
                    assert "eval = MatchIt_ok" in src[21]
                    assert all(
                        "eval = FALSE" in src[j - 1]
                        for j in (56, 64, 71, 131, 141, 196, 204)
                    )
                    assert (
                        "setx(fit, treat = 0)" in src[64]
                        and "setx1(fit, treat = 1)" in src[65]
                    )
                    assert (
                        "Zelig::sim(fit)" in src[71] and "clarify::sim(fit)" in src[96]
                    )
                    assert "sim_setx(s" in src[102]
                if label == "c":
                    assert "eval=FALSE" in src[143] and "eval" not in src[132]
                    assert "m_iv <- ivreg(" in src[134] and "m_iv <- ivreg(" in src[144]
                    assert (
                        src[151] == "summary(m_iv)"
                        and "m_list <- list(OLS = m_ols, IV = m_iv)" in src[165]
                    )
                    assert (
                        src[166] == "msummary(m_list)"
                        and "modelplot(m_list" in src[175]
                    )
                    assert (
                        "education + poly(experience" in r[33][1].split("Residuals:")[0]
                    )
                    assert "0.074009" in r[24][1] and "0.13295" in r[33][1]
    print("四文前缀与原件、示例条件及同名实参已核")


if __name__ == "__main__":
    assert __debug__
    cli = argparse.ArgumentParser()
    cli.add_argument("--packages", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", type=Path)
    args = cli.parse_args()
    for f, d in read(ROOT / "首份登记.json")["files"].items():
        assert digest(ROOT / f) == d
    for f in ["a", "b", "c", "d", "旧法", "读数", "回代"]:
        meta(ROOT / f / "run.json")
    o = {i: bundle(i) for i in "abcd"}
    assert sum(len(v["quotes"]) for v in o.values()) == 36
    assert sum(v["score_count"] for v in o.values()) == 53
    if args.packages:
        trace(args.packages)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(o, f, ensure_ascii=False, indent=1)
    if args.check:
        assert read(args.check) == o
