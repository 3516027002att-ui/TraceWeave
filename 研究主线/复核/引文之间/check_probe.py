"""从四个原始版本的成对距离检查归因对象。无权重即可复核。"""

from pathlib import Path
import argparse
import json
import re
import sys
from itertools import product
from hashlib import sha256
from collections import Counter
import numpy as np
from material import questions

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from four_readers import HASH, FOLDERS


def h(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def labels(rows):
    assert list(questions()) == rows
    assert len({x["id"] for x in rows}) == 32
    keys = {}
    for item in rows:
        label = item["id"]
        # 不从两个数字直接生成答案。核接收对象所在句，只取该句限定。
        clauses = item["body"].split("estimation than for OLS. ")[1].split(". ")
        assert len(clauses) == 2
        uses = {}
        for j, clause in enumerate(clauses):
            [target] = [
                s
                for s in ("ethnicity", "the quadratic component of experience")
                if s in clause
            ]
            [degree] = re.findall(
                r"\b(?:partly|solely|partially|exclusively)\b", clause
            )
            uses[target] = (j, int(degree in ["solely", "exclusively"]))
        assert len(uses) == 2
        for j, p in enumerate(item["prompts"]):
            q = p.split("\n")[1]
            [target] = [k for k in uses if k in q]
            slot, gold = uses[target]
            assert slot == (int(label[2]) ^ (j % 2)) and gold == int(label[slot + 3])
            keys[label, j] = (slot, gold)
    assert len(keys) == 128 and Counter(keys.values()) == {
        (i, j): 32 for i, j in product([0, 1], repeat=2)
    }
    return keys


def relative(z):
    z = np.asarray(z, dtype=float).reshape(4, -1)
    assert np.isfinite(z).all()

    def d(i, j):
        return float(np.sum(np.square(z[i] - z[j])))

    a, b = (d(0, 2) + d(1, 3)) / 2, (d(0, 1) + d(2, 3)) / 2
    # 两算法互查，正交对比中交互同量进入两个距离。
    first = z[2] + z[3] - z[0] - z[1]
    second = z[1] + z[3] - z[0] - z[2]
    joint = z[0] + z[3] - z[1] - z[2]
    aa, bb, ab = map(lambda x: float(x @ x / 4), [first, second, joint])
    assert np.allclose([a, b], [aa + ab, bb + ab], rtol=1e-8, atol=1e-11)
    m = (a - b) / (a + b) if a + b > 1.0e-12 else 0.0
    pred = None if abs(m) <= 1.0e-4 else int(m < 0)
    return dict(D=[a, b], joint=ab, margin=m, choice=pred)


def inspect(root, k, rows, keys, token_check):
    correct = {}
    criterion = {}
    score_deltas = {}
    meta = []
    for group in ("00", "01", "10", "11"):
        src = root / k / (group + ".json")
        fs = src.with_suffix(".npz")
        r = load(src)
        m = r["meta"]
        assert (
            m["key"] == k
            and m["g"] == group
            and m["revision"] == FOLDERS[k]
            and m["weight"] == HASH[k]
        )
        assert m["arrays"] == h(fs) and m["input"] == h(ROOT / "inputs.json")
        program = "probe_bloom.py" if k == "bloom" else "probe.py"
        assert m["core"] == h(ROOT.parent / "four_readers.py") and m["script"] == h(
            ROOT / program
        )
        assert (
            0 < m["peak"] < 550 * 2**20
            and m["available"] >= 330
            and 0 < m["count"] <= 1800
        )
        assert len(m["obs"]) == len(set(m["obs"])) == 40
        meta.append(m)
        docs = [row for row in rows if row["id"][:2] == group]
        assert len(docs) == 8 and len(r["answers"]) == 32
        tail = np.array(m["output_ids"]).reshape(8, 5)
        assert len(set(tail[:, 0])) == len(set(tail[:, 1:].flat)) == 1
        if token_check:
            from tokenizers import Tokenizer

            path = (
                Path.home() / ".cache/huggingface/hub"
                if k == "dec"
                else Path("D:/model/OpenO1")
            ) / FOLDERS[k]
            assert (
                h(path / "config.json") == m["config"]
                and h(path / "tokenizer.json") == m["tokenizer"]
            )
            t = Tokenizer.from_file(str(path / "tokenizer.json"))

            def ids(x):
                return t.encode(x, add_special_tokens=False).ids

            for idx, doc in enumerate(docs):
                body = ids(doc["body"])
                for prompt in doc["prompts"]:
                    question = ids(prompt)
                    if k == "bloom":
                        assert question[: len(body)] == ids(doc["body"] + "\n")
                        assert question[: len(body) - 1] == body[:-1]
                        assert t.decode([question[len(body) - 1]]) == ".\n"
                        assert t.decode([body[-1]]) == "."
                    else:
                        assert question[: len(body)] == body
                for z, p in enumerate([doc["body"], *doc["prompts"]]):
                    seq = ids(p)
                    assert (
                        m["output_pos"][idx * 5 + z] == len(seq) - 1
                        and tail[idx, z] == seq[-1]
                    )
        scores = np.zeros((8, 4))
        for n, ans in enumerate(r["answers"]):
            i, j = divmod(n, 4)
            assert ans["row"] == docs[i]["id"] and ans["col"] == j
            assert ans["length"] == m["output_pos"][i * 5 + j + 1] + 1
            if token_check:
                txt = docs[i]["prompts"][j]
                assert [ids(txt + c)[len(ids(txt)) :] for c in (" no", " yes")] == ans[
                    "ids"
                ]
            assert len(ans["ids"]) == len(ans["logp"]) == 2
            assert all(
                0 < len(tok) == len(lp) and all(y <= 0 and np.isfinite(y) for y in lp)
                for tok, lp in zip(ans["ids"], ans["logp"])
            )
            delta = sum(ans["logp"][1]) - sum(ans["logp"][0])
            assert delta == ans["difference"]
            scores[i, j] = delta
            actual = None if abs(delta) <= 1.0e-4 else int(delta > 0)
            gold = keys[ans["row"], j][1]
            correct[(ans["row"], j)] = [gold, actual, delta]
        with np.load(fs, allow_pickle=False) as q:
            assert sorted(map(int, q.files)) == m["layers"]
            recorded = {key: q[key].reshape(8, 5, -1) for key in q.files}
            assert all(
                v.dtype == np.float32
                and v.shape[2] == m["shape"][1]
                and np.isfinite(v).all()
                for v in recorded.values()
            )
            assert all(
                (recorded["0"][:, i, :] == recorded["0"][0, i, :]).all()
                for i in range(5)
            )
        recorded["answer"] = np.concatenate(
            [np.zeros((8, 1, 1)), scores[:, :, None]], axis=1
        )
        for level, arr in recorded.items():
            criterion.setdefault(level, {})
            for side in (0, 1):
                chunk = arr[4 * side : 4 * side + 4]
                assert [x["id"] for x in docs[4 * side : 4 * side + 4]] == [
                    group + str(side) + ab for ab in ("00", "01", "10", "11")
                ]
                body = relative(chunk[:, 0, :])
                for j in range(4):
                    key = group + str(side) + str(j)
                    row = relative(chunk[:, j + 1, :])
                    slot = keys[docs[4 * side]["id"], j][0]
                    row.update(
                        slot=slot,
                        ok=int(row["choice"] == slot),
                        body=body["choice"],
                        body_m=body["margin"],
                    )
                    criterion[level][key] = row
                    if level == "answer":
                        v = chunk[:, j + 1, 0]
                        # 两个其它词的条件都要使 yes 分数随自身由部分到完全而上升。
                        changes = (
                            [v[2] - v[0], v[3] - v[1]]
                            if slot == 0
                            else [v[1] - v[0], v[3] - v[2]]
                        )
                        score_deltas[key] = list(map(float, changes))
    totals = {}
    for level, g in criterion.items():
        assert len(g) == 32
        groups = 0
        for label in ("00", "01", "10", "11"):
            block = [v for key, v in g.items() if key.startswith(label)]
            assert len(block) == 8
            groups += int(all(v["ok"] for v in block))
            assert sum(int(v["slot"] == v["body"]) for v in block) <= 4
        totals[level] = dict(
            right=sum(v["ok"] for v in g.values()),
            tie=sum(v["choice"] is None for v in g.values()),
            first=sum(v["choice"] == 0 for v in g.values()),
            groups=groups,
            body=sum(int(v["slot"] == v["body"]) for v in g.values()),
            matched_both=sum(
                g[p + str(j)]["ok"] * g[p + str(j + 1)]["ok"]
                for p in {key[:3] for key in g}
                for j in (0, 2)
            ),
        )
        assert totals[level]["body"] <= 16
    assert totals["0"]["tie"] == 32
    ans_count = sum(x == y for x, y, _ in correct.values())
    n_flips = sum(
        all(
            correct[d["id"], j][0] == correct[d["id"], j][1]
            for d in rows
            if d["id"][:3] == key[:3]
        )
        for key in criterion["answer"]
        for j in [int(key[3])]
    )
    n_moved = sum(min(v) > 1.0e-4 for v in score_deltas.values())
    advances = dict(
        right=ans_count,
        ties=sum(x[1] is None for x in correct.values()),
        yes=sum(x[1] == 1 for x in correct.values()),
        full=n_flips,
        move=n_moved,
    )
    resources = dict(
        nodes=sum(m["count"] for m in meta),
        raw=sum(m["raw"] for m in meta),
        seconds=sum(m["seconds"] for m in meta),
        peak=max(m["peak"] for m in meta),
        free=min(m["available"] for m in meta),
    )
    print(k, advances, resources)
    for key, s in totals.items():
        print(key, s)
    return dict(
        answers=advances,
        resources=resources,
        summary=totals,
        details=criterion,
        score_change=score_deltas,
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "配对")
    p.add_argument("--tokenizers", action="store_true")
    p.add_argument("--models", nargs="+", default=["qwen", "dec", "bloom", "smol"])
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    docs = load(ROOT / "inputs.json")
    key = labels(docs)
    res = {k: inspect(args.root, k, docs, key, args.tokenizers) for k in args.models}
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
    if args.check:
        assert res == load(args.check)
