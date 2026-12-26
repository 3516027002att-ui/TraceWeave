import json
from pathlib import Path

EPS = 1e-4
RS = ["00", "01", "10", "11"]
CS = ["00", "01", "10", "11", "source"]


def truth(r):
    return int(r[0]) ^ int(r[1])


def correct_answer(r, c):
    z = truth(r)
    if c == "source":
        return z
    return int(c[z])


def score(row):
    _, _, l0, l1 = row
    return sum(l1) - sum(l0)


def main():
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    result = {}
    problems = []

    for model, obj in data.items():
        if not isinstance(obj, dict) or "scores" not in obj or "dist" not in obj:
            problems.append(f"{model}: 缺少 scores 或 dist")
            continue

        rows = obj["scores"]
        seen = {}
        for row in rows:
            if not isinstance(row, list) or len(row) != 4:
                problems.append(f"{model}: scores 行格式错误 {row!r}")
                continue
            r, c, l0, l1 = row
            key = (str(r), str(c))
            if key in seen:
                problems.append(f"{model}: 重复格 {key}")
            seen[key] = row

        expected = {(r, c) for r in RS for c in CS}
        missing = expected - set(seen)
        extra = set(seen) - expected
        if len(rows) != 20 or missing or extra:
            problems.append(
                f"{model}: scores 应为 20 格且无缺失重复，实际 {len(rows)}，"
                f"缺失 {sorted(missing)}，多余 {sorted(extra)}"
            )
            continue

        s = {(r, c): score(seen[(r, c)]) for r in RS for c in CS}

        hits = []
        for c in CS:
            count = 0
            for r in RS:
                val = s[(r, c)]
                if abs(val) > EPS and (1 if val > 0 else 0) == correct_answer(r, c):
                    count += 1
            hits.append(count)

        edges = []
        edge_pairs = [("00", "01"), ("00", "10"), ("01", "11"), ("10", "11")]
        for c in ["01", "10", "source"]:
            count = 0
            for r1, r2 in edge_pairs:
                a1, a2 = correct_answer(r1, c), correct_answer(r2, c)
                if a1 == a2:
                    continue
                r_pos, r_neg = (r1, r2) if a1 == 1 else (r2, r1)
                if s[(r_pos, c)] - s[(r_neg, c)] > EPS:
                    count += 1
            edges.append(count)

        contrast = [s[(r, "01")] - s[(r, "10")] for r in RS]

        dist = obj["dist"]
        pairs = {}
        for layer, mat in dist.items():
            if not isinstance(mat, list) or len(mat) != 4 or any(len(row) != 4 for row in mat):
                problems.append(f"{model}: dist 层 {layer} 不是 4x4 矩阵")
                continue

            def pair_dist(i, j):
                return (float(mat[i][j]) + float(mat[j][i])) / 2.0

            same_first = (pair_dist(0, 1) + pair_dist(2, 3)) / 2.0
            same_last = (pair_dist(0, 2) + pair_dist(1, 3)) / 2.0
            same_z = (pair_dist(0, 3) + pair_dist(1, 2)) / 2.0
            pairs[layer] = [same_first, same_last, same_z]

        result[model] = {
            "hits": hits,
            "edges": edges,
            "contrast": contrast,
            "pairs": pairs,
        }

    for msg in problems:
        print("问题:", msg)
    if not problems:
        print("复核通过: 每份各 20 格，无缺失重复。")

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
