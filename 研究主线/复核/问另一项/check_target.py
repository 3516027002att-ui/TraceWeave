"""按两个效应的原句、实际问法识别答案。核验原始续写分数与四层读数。"""

from pathlib import Path
import argparse
import hashlib
import re
import json
import sys
from collections import Counter
import numpy as np
from build import make

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from four_readers import FOLDERS, HASH  # noqa: E402

EPS = 1e-4
FIRST = (1, -1, -1, 1)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def analyse_inputs():
    for file, sha in read(ROOT / "运行前.json")["files"].items():
        assert digest(ROOT / file) == sha
    for f, raw in make():
        assert (ROOT / f).read_bytes() == raw
    rows = read(ROOT / "inputs.json")
    gold = {}
    controls = Counter()
    for r in rows:
        left, right = r["body"].split("estimation than for OLS. ")[1].split(". ")
        claims = []
        for s in (left, right):
            [effect] = re.findall(
                r"(ethnicity|the quadratic component of experience)", s
            )
            [word] = re.findall(r"\b(?:solely|exclusively|partly|partially)\b", s)
            claims.append((effect, int(word in ("solely", "exclusively"))))
        assert claims[0][0] != claims[1][0]
        for j, p in enumerate(r["prompts"]):
            assert p.startswith(r["body"] + "\n")
            q = p.split("\n")[1]
            [name] = re.findall(r"Reference effect: ([a-z ]+)\.", q)
            [other] = re.findall(r"for the (other|named) effect", q)
            [shown] = [i for i, (s, _) in enumerate(claims) if s == name]
            used = 1 - shown if other == "other" else shown
            assert (used == 0) == (FIRST[j] * (-1) ** int(r["id"][2]) > 0)
            gold[r["id"], j] = (used, claims[used][1])
            controls["name_position"] += int(used == shown)
            controls["name_answer"] += int(claims[used][1] == claims[shown][1])
            controls["name_yes"] += claims[shown][1]
            assert claims[used][1] == int(r["id"][3 + used])
    assert len(gold) == 128 and controls == dict(
        name_position=64, name_answer=96, name_yes=64
    )
    return rows, gold


def check_tokens(k, rows, meta):
    from tokenizers import Tokenizer

    home = (
        Path.home() / ".cache/huggingface/hub"
        if k == "dec"
        else Path("D:/model/OpenO1")
    )
    root = home / FOLDERS[k]
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    same = {}
    diffs = Counter()
    for r in rows:
        for j in (0, 1):
            p, q = r["prompts"][j], r["prompts"][j + 2]
            a, b = encode(p), encode(q)
            assert len(p) == len(q) and a.offsets == b.offsets
            assert p.replace("the named effect", "the other effect") == q
            [i] = [
                i for i, (x, y) in enumerate(zip(a.ids, b.ids, strict=True)) if x != y
            ]
            lo, hi = a.offsets[i]
            assert p[lo:hi].strip() == "named" and q[lo:hi].strip() == "other"
            diffs["asked"] += 1
        same[r["id"]] = encode(r["body"]).ids
    for label, ids in same.items():
        for j in (3, 4):
            if label[j] != "0":
                continue
            alt = same[label[:j] + "1" + label[j + 1 :]]
            i = 0
            while ids[i] == alt[i]:
                i += 1
            tail = 0
            while (
                tail < min(len(ids), len(alt)) - i and ids[-tail - 1] == alt[-tail - 1]
            ):
                tail += 1
            diffs[f"degree {len(ids) - i - tail} to {len(alt) - i - tail}"] += 1
    for m in meta:
        assert m["tokenizer"] == digest(root / "tokenizer.json") and m[
            "config"
        ] == digest(root / "config.json")
        group = m["g"]
        part = [r for r in rows if r["id"][:2] == group]
        rec = read(ROOT / "配对" / k / (group + ".json"))["answers"]
        for idx, r in enumerate(part):
            for j, s in enumerate([r["body"], *r["prompts"]]):
                ids = encode(s).ids
                assert (
                    ids[-1] == m["output_ids"][5 * idx + j]
                    and len(ids) - 1 == m["output_pos"][5 * idx + j]
                )
                if j == 0:
                    continue
                for suffix, tgt in zip(
                    [" no", " yes"], rec[4 * idx + j - 1]["ids"], strict=True
                ):
                    assert ids + tgt == encode(s + suffix).ids
    return dict(diffs)


def margins(z):
    # 每个正文次序、问题，四种强弱组合。
    x = z.reshape(2, 4, 5, -1).astype(float)
    v = (x[:, 2] + x[:, 3] - x[:, 0] - x[:, 1]) / 2
    w = (x[:, 1] + x[:, 3] - x[:, 0] - x[:, 2]) / 2
    joint = (x[:, 0] + x[:, 3] - x[:, 1] - x[:, 2]) / 2
    a = np.square(v).sum(-1) + np.square(joint).sum(-1)
    b = np.square(w).sum(-1) + np.square(joint).sum(-1)

    def d(i, j):
        return np.square(x[:, i] - x[:, j]).sum(-1)

    np.testing.assert_allclose(a, (d(0, 2) + d(1, 3)) / 2, atol=1e-10)
    np.testing.assert_allclose(b, (d(0, 1) + d(2, 3)) / 2, atol=1e-10)
    return np.divide(a - b, a + b, out=np.zeros_like(a), where=a + b > 1e-12)


def test(k, rows, gold, verify_tok):
    allm = []
    by_layer = {}
    direct = Counter()
    examples = {}
    for group in ("00", "01", "10", "11"):
        loc = ROOT / "配对" / k / group
        x = read(loc.with_suffix(".json"))
        m = x["meta"]
        allm.append(m)
        assert (m["key"], m["g"], m["weight"], m["revision"]) == (
            k,
            group,
            HASH[k],
            FOLDERS[k],
        )
        assert m["input"] == digest(ROOT / "inputs.json") and m["core"] == digest(
            ROOT.parent / "four_readers.py"
        )
        assert m["script"] == digest(
            ROOT / ("probe_bloom.py" if k == "bloom" else "probe.py")
        )
        assert m["arrays"] == digest(loc.with_suffix(".npz"))
        assert (
            m["available"] >= 330
            and 0 < m["peak"] <= 550 * 2**20
            and 0 < m["count"] <= 1800
        )
        assert len(set(m["obs"])) == len(m["obs"]) == 40
        with np.load(loc.with_suffix(".npz"), allow_pickle=False) as source:
            assert sorted(map(int, source.files)) == m["layers"]
            arrays = {s: source[s] for s in source}
            for v in arrays.values():
                assert (
                    v.dtype == np.float32
                    and list(v.shape) == m["shape"]
                    and np.isfinite(v).all()
                )
            assert np.all(arrays["0"][1::5] == arrays["0"][1]) and np.all(
                arrays["0"][0::5] == arrays["0"][0]
            )
        assert len(x["answers"]) == 32
        score = np.zeros((2, 4, 5))
        truth = np.zeros((2, 4, 5))
        for i, r in enumerate(x["answers"]):
            j = i % 4
            label = group + format(i // 4, "03b")
            assert r["col"] == j and r["row"] == label
            assert r["length"] == m["output_pos"][(i // 4) * 5 + j + 1] + 1
            for toks, lp in zip(r["ids"], r["logp"], strict=True):
                assert 0 < len(toks) == len(lp) and all(
                    t <= 0 and np.isfinite(t) for t in lp
                )
            a, b = r["logp"]
            y = sum(b) - sum(a)
            assert y == r["difference"]
            score[i // 16, (i // 4) % 4, j + 1] = y
            target = gold[label, j][1]
            truth[i // 16, (i // 4) % 4, j + 1] = target
            direct["right"] += int((y if target else -y) > EPS)
            direct["yes"] += int(y > EPS)
            direct["tie"] += int(abs(y) <= EPS)
            direct["other_right" if j >= 2 else "named_right"] += int(
                (y if target else -y) > EPS
            )
        correct = (score * (2 * truth - 1) > EPS)[:, :, 1:]
        direct["correct_sets"] += int(correct.all(axis=1).sum())
        direct["joint"] += int(correct.all())
        arrays["answer"] = score
        target_sign = np.array([FIRST, [-v for v in FIRST]])
        delta = score[:, 2, 1:] - score[:, 1, 1:]
        direct["signed"] += int((delta * target_sign > EPS).sum())
        direct["signed_group"] += int(np.all(delta * target_sign > EPS))
        examples[group] = dict(signed=delta.tolist())
        for level, v in arrays.items():
            raw = margins(v)
            z = raw[:, 1:]
            names = z[:, 0::2] - z[:, 1::2]
            flips = z[:, :2] - z[:, 2:]
            expected = np.array([[1, -1], [-1, 1]])
            name_sign = names * expected
            single = z * target_sign
            # 核对给定名称时 named 与 other 的双向差。
            info = dict(
                m=z.tolist(),
                body=raw[:, 0].tolist(),
                names=names.tolist(),
                flips=flips.tolist(),
                passed=bool((name_sign > EPS).all()),
                named=bool((name_sign[:, 0] > EPS).all()),
                other=bool((name_sign[:, 1] > EPS).all()),
                follows_name=bool(
                    (name_sign[:, 0] > EPS).all() and (name_sign[:, 1] < -EPS).all()
                ),
                single=int((single > EPS).sum()),
                single_group=bool((single > EPS).all()),
                switches=int((flips * expected > EPS).sum()),
                switch_group=bool((flips * expected > EPS).all()),
            )
            by_layer.setdefault(level, {})[group] = info
    totals = {
        level: {
            f: sum(v[f] for v in groups.values())
            for f in (
                "passed",
                "named",
                "other",
                "follows_name",
                "single",
                "single_group",
                "switches",
                "switch_group",
            )
        }
        for level, groups in by_layer.items()
    }
    resources = dict(
        seconds=sum(m["seconds"] for m in allm),
        peak=max(m["peak"] for m in allm),
        free=min(m["available"] for m in allm),
        nodes=sum(m["count"] for m in allm),
        raw=sum(m["raw"] for m in allm),
    )
    print(k, dict(direct), resources)
    tok_stats = check_tokens(k, rows, allm) if verify_tok else None
    if verify_tok:
        print(tok_stats)
    for level, d in totals.items():
        print(level, *d.values())
    return dict(
        summary=totals,
        direct=direct,
        details=by_layer,
        examples=examples,
        resources=resources,
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    rows, gold = analyse_inputs()
    res = {
        k: test(k, rows, gold, args.tokenizers)
        for k in ["dec", "qwen", "bloom", "smol"]
    }
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False, allow_nan=False)
    if args.check:
        assert res == read(args.check)
