"""换问事前.md。只读原始向量和逐 token 对数概率，不动分词器或模型。"""

from pathlib import Path
import json
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parent
EPS = 1e-4


def read(p):
    return json.loads(p.read_bytes())


def analyse(model, stored):
    results = {}
    signed = {}
    paired = {}
    for group in ("00", "01", "10", "11"):
        src = ROOT / "配对" / model / group
        r = read(src.with_suffix(".json"))
        logits = np.zeros((2, 4, 4))
        for i, row in enumerate(r["answers"]):
            a, b = divmod(i, 4)
            assert row["row"] == group + format(a, "03b") and row["col"] == b
            logits[a // 4, a % 4, b] = sum(row["logp"][1]) - sum(row["logp"][0])
        with np.load(src.with_suffix(".npz"), allow_pickle=False) as x:
            levels = {k: x[k].astype(float).reshape(2, 4, 5, -1) for k in x.files}
        levels["answer"] = np.concatenate([np.zeros((2, 4, 1)), logits], axis=2)[
            ..., None
        ]
        for level, z in levels.items():
            # 四个版本按 00,01,10,11 编号
            ds = lambda i, j: np.sum((z[:, i] - z[:, j]) ** 2, axis=-1)
            left = ds(0, 2) + ds(1, 3)
            right = ds(0, 1) + ds(2, 3)
            total = left + right
            rel = np.divide(
                left - right, total, out=np.zeros_like(left), where=total > 2e-12
            )
            for s in (0, 1):
                gold = stored[model]["details"][level]
                for j in range(4):
                    v = gold[group + str(s) + str(j)]
                    np.testing.assert_allclose(
                        [rel[s, j + 1], rel[s, 0]],
                        [v["margin"], v["body_m"]],
                        atol=1e-10,
                    )
            dif = rel[:, 1::2] - rel[:, 2::2]
            hits = (dif[0] > EPS) & (dif[1] < -EPS)
            results.setdefault(level, {})[group] = dict(
                delta=dif.tolist(), passes=hits.tolist()
            )
        # “左完全、右部分”减“左部分、右完全”，同时与原始答案核对
        contrast = logits[:, 2] - logits[:, 1]
        sign = np.array([[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]])
        signed[group] = dict(
            delta=contrast.tolist(), correct=(sign * contrast > EPS).tolist()
        )
        mean = logits.mean(axis=1, keepdims=True)
        paired[group] = dict(means=mean.reshape(2, 4).tolist())
    summary = {
        k: [
            sum(sum(t["passes"]) for t in v.values()),
            sum(all(t["passes"]) for t in v.values()),
        ]
        for k, v in results.items()
    }
    cue = np.asarray([v["correct"] for v in signed.values()]).reshape(4, 2, 2, 2)
    counts = [
        int(cue.sum()),
        int(cue.all(axis=(1, 3)).sum()),
        int(cue.all(axis=(1, 2, 3)).sum()),
    ]
    print(model, summary, counts)
    return dict(
        pairs=results, totals=summary, signed=signed, counts=counts, mean=paired
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    ref = read(ROOT / "配对核对.json")
    x = {k: analyse(k, ref) for k in ["qwen", "dec", "bloom", "smol"]}
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(x, f, indent=1, allow_nan=False)
    if args.check:
        assert read(args.check) == x
