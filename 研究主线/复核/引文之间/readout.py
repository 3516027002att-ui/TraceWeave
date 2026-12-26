"""生成两个固定查询，另从原始向量重算，绝不加载模型。"""

from pathlib import Path
from hashlib import sha256
import argparse
import json
import gzip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "未见方法/c"


def read(p):
    return json.loads(p.read_bytes())


def requests():
    orig = read(ROOT / "request.json")
    assert orig["ids"][1104] == 26170
    assert (
        orig["ids"]
        == json.loads(gzip.decompress((ROOT / "tokens.json.gz").read_bytes()))["ids"]
    )
    extra = [
        dict(row=100 + j, s=1109, r=1123, keys=[[i, i] for i in span])
        for j, span in enumerate((range(1100, 1105), range(1105, 1109)))
    ]
    for k, code in enumerate([26170, 20417]):
        ids = orig["ids"].copy()
        ids[1104] = code
        yield str(k), dict(ids=ids, rows=orig["rows"] + extra)


def check(dir_):
    import numpy as np

    results = {}
    old = read(ROOT / "reading.json")

    def vec(d, n):
        return np.load(d / (n + ".npy"), allow_pickle=False).astype(float)

    def digest(p):
        return sha256(p.read_bytes()).hexdigest()

    for k, x in requests():
        folder = dir_ / k
        assert read(dir_ / (k + ".json")) == x
        r = read(folder / "result.json")
        m = r["meta"]
        assert m["request_sha256"] == digest(dir_ / (k + ".json"))
        for name in (
            "program_sha256",
            "original_sha256",
            "weight_file_sha256",
            "tokenizer_file_sha256",
            "revision",
        ):
            assert m[name] == old["meta"][name]
        assert m["request_token_count"] == 1225
        assert (
            m["peak_working_set_bytes"] <= 650 * 2**20 and m["min_available_mib"] >= 400
        )
        Q, K = vec(folder, "q"), vec(folder, "k")
        assert Q.shape == (4, 8, 256) and K.shape == (16, 2, 256)
        for name, val in (("q", Q), ("k", K)):
            pos = name + "_pos"
            assert np.array_equal(
                val[[r[pos].index(i) for i in old[pos]]], vec(ROOT, name)
            )
        scores = {}
        D = {s["i"]: s["score"] for s in r["scores"]}
        assert len(D) == len(r["scores"]) == 16
        for row in x["rows"]:
            qr, qs = (Q[r["q_pos"].index(row[pos])] for pos in ["r", "s"])
            for src, i in row["keys"]:
                v = K[r["k_pos"].index(i)]
                val = float(
                    sum(qr[h] @ v[h // 4] - qs[h] @ v[h // 4] for h in range(8)) / 128
                )
                assert abs(D[i] - val) < 1.0e-11
                if i >= 1100:
                    scores[i] = val
        best = max(scores.values())
        rank = 1 + sum(d > scores[1104] + 0.0001 for d in scores.values())
        winners = [i for i, v in scores.items() if best - v <= 0.0001]
        print(k, rank, winners, [(i, round(y, 4)) for i, y in sorted(scores.items())])
        results[k] = dict(
            rank=rank,
            winners=winners,
            scores=scores,
            seconds=m["total_seconds"],
            peak=m["peak_working_set_bytes"],
            free=m["min_available_mib"],
        )
    return json.loads(json.dumps(results))


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--make", type=Path)
    p.add_argument("--read", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    if args.make:
        args.make.mkdir(exist_ok=False)
        for k, x in requests():
            (args.make / k).mkdir()
            with (args.make / (k + ".json")).open("x", encoding="utf8") as f:
                json.dump(x, f, separators=(",", ":"))
    if args.read:
        a = check(args.read)
        if args.out:
            with args.out.open("x", encoding="utf8") as f:
                json.dump(a, f, indent=1)
        if args.check:
            assert a == read(args.check)
