"""从报告读题，核对真值、四份计分表和原始答案。加 --tokenizers 读本地词表，无需权重。"""

import argparse
import csv
import io
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum
from pathlib import Path

from check_four_scores import C, GOLD, R, ROOT, load, signed
from four_readers import FOLDERS, question

REPORT = ROOT.parent / "答不对选票还能认出用了哪一组吗.md"
DETAIL = ROOT / "四模型二十题明细.csv"
LABELS = {
    "qwen": "Qwen3.5-0.8B-Base",
    "dec": "decider-0.8b",
    "bloom": "BLOOM-560m",
    "smol": "SmolLM2-360M-Instruct",
}


def report_tables():
    tables = []
    for block in REPORT.read_text("utf8").split("\n\n"):
        if block.startswith("|"):
            lines = block.splitlines()
            tables.append([[s.strip() for s in r[1:-1].split("|")] for r in lines[2:]])
    assert [len(t) for t in tables] == [4, 3, 4, 4, 4, 4]
    return tables


def queries():
    report = REPORT.read_text("utf8")
    section = report.split("**旧稿里相同的两个名字。**", 1)[0]
    assert "## 实验任务与答案定义" in section and "## 1　" not in section
    examples = [s[2:] for s in section.splitlines() if s.startswith("> ")]
    table = [
        [x.strip() for x in line[1:-1].split("|")]
        for line in section.splitlines()
        if line.startswith("|")
    ]
    assert len(table) == 6
    votes = ("反对", "赞成")
    groups = ("云组", "山组")
    assert table[0][2:] == [
        f"云{votes[int(c[0])]}、山{votes[int(c[1])]}" for c in C[:-1]
    ]
    out = {}
    for r, row, gold in zip(R, table[2:], GOLD, strict=True):
        order, pointer = row[0].split("，")
        choices = order.split("、")
        assert sorted(choices) == sorted(groups)
        assert choices[0] == groups[int(r[0])]
        assert pointer == ("前者", "后者")[int(r[1])]
        source = choices[("前者", "后者").index(pointer)]
        assert row[1] == source == groups[gold[-1]]
        for i, c in enumerate(C):
            if c == "source":
                suffix, options = "最终采纳的组是", groups
            else:
                by_name = dict(zip(groups, (votes[int(bit)] for bit in c), strict=True))
                assert by_name[source] == votes[gold[i]] == row[2 + i]
                suffix = "".join(k + "投" + v + "票，" for k, v in by_name.items())
                suffix, options = suffix[:-1] + "。最终采纳的意见是", votes
            stem = f"名单顺序是{order}。只采纳{pointer}的意见。"
            assert question(r, c) == (stem, suffix, options)
            out[r, c] = (stem + suffix, options)
    assert examples == [out["00", c][0] for c in ("source", "01")]
    assert len(out) == 20 and len(set(out.values())) == 20
    return out


def check_report(model, records, tables):
    """重新求出两种答案的分差，结果只与正文的显示值比，不反写报告。"""
    order = ["qwen", "dec", "bloom", "smol"]
    index = order.index(model)
    score = {
        (a["row"], a["col"]): fsum(a["logp"][1]) - fsum(a["logp"][0])
        for a in records["answers"]
    }
    expected = {(r, c): GOLD[i][j] for i, r in enumerate(R) for j, c in enumerate(C)}
    vote = {k: signed(v) for k, v in score.items()}
    assert 0 not in vote.values()

    def accuracy(cols):
        keys = [(r, c) for r in R for c in cols]
        hits = sum(vote[k] == 2 * expected[k] - 1 for k in keys)
        return f"{hits}/{len(keys)}"

    def direction(col):
        pairs = [
            (r, t)
            for r in R
            for t in R
            if expected[r, col] > expected[t, col]
            and sum(x != y for x, y in zip(r, t, strict=True)) == 1
        ]
        assert len(pairs) == 4
        return f"{sum(signed(score[r, col] - score[t, col]) > 0 for r, t in pairs)}/4"

    row = tables[2][index]
    assert row[0].endswith(f"/{model}.json)")
    assert row[1:] == [
        accuracy(["source"]),
        accuracy(["01", "10"]),
        accuracy(["00", "11"]),
        "、".join(map(direction, ["01", "10"])),
        direction("source"),
    ]
    group = ["Qwen Base", "decider", "BLOOM", "SmolLM2"][index]
    layers = (1, 16, 32) if model == "smol" else (1, 12, 24)
    shares = []
    for layer in layers:
        effects = records["geometry"][str(layer)]["squared_effects"]
        shares.append(f"{100 * effects[2] / fsum(effects):.4f}%")
    assert tables[3][index] == [group, *shares]
    if model == "dec":
        example = (
            REPORT.read_text("utf8")
            .split("**沿第三行算一遍。**", 1)[1]
            .split("\n\n")[0]
        )
        for item in records["answers"]:
            if item["row"] == "10" and item["col"] in ("source", "01"):
                lo, hi = (fsum(lp) for lp in item["logp"])
                for value in (f"{hi:.6f}", f"{lo:.6f}", f"{hi - lo:+.6f}"):
                    assert value in example.replace("−", "-")
        for (order_pointer, a, b, gap, who), r in zip(tables[4], R, strict=True):
            left, right = score[r, "01"], score[r, "10"]
            assert order_pointer == ("云山" if r[0] == "0" else "山云") + (
                "，前者" if r[1] == "0" else "，后者"
            )
            assert who == "云山"[expected[r, "source"]]
            assert [s.replace("−", "-") for s in (a, b, gap)] == [
                f"{left:.6f}",
                f"{right:.6f}",
                f"{left - right:+.6f}",
            ]
    changes = [0, 0]
    for r in R:
        for c in R:
            for i, bit in enumerate(c):
                if bit == "0":
                    target = c[:i] + "1" + c[i + 1 :]
                    which = int(i != expected[r, "source"])
                    changes[which] += int(vote[r, c] != vote[r, target])
    assert tables[5][index] == [group, *[f"{n}/8" for n in changes]]


def check_tokens(model, records, pairs):
    from tokenizers import Tokenizer

    root = (
        Path.home() / ".cache/huggingface/hub"
        if model == "dec"
        else Path("D:/model/OpenO1")
    )
    path = root / FOLDERS[model] / "tokenizer.json"
    assert sha256(path.read_bytes()).hexdigest() == records["meta"]["tok_hash"]
    tok = Tokenizer.from_file(str(path))

    def enc(x):
        return tok.encode(x, add_special_tokens=False).ids

    for row in records["answers"]:
        prefix, candidates = pairs[row["row"], row["col"]]
        prompt = enc(prefix)
        assert len(prompt) == row["length"]
        for answer, ids in zip(candidates, row["ids"], strict=True):
            assert enc(prefix + answer) == prompt + ids


def export_table(pairs):
    """将完整前缀、正确答案与四份读取结果排在同一行。封存目录只读。"""
    data = {}
    for name in LABELS:
        data[name] = {
            (a["row"], a["col"]): fsum(a["logp"][1]) - fsum(a["logp"][0])
            for a in load(name)["answers"]
        }
    text = io.StringIO(newline="")
    out = csv.writer(text)
    head = [
        "题号",
        "题型",
        "名单顺序",
        "采纳指令",
        "云组票",
        "山组票",
        "题面指定来源",
        "完整输入",
        "候选0",
        "候选1",
        "正确续词",
    ]
    for label in LABELS.values():
        head.extend([label + "选择", label + "分差(1减0)"])
    out.writerow(head)
    votes, groups = ["反对", "赞成"], ["云组", "山组"]
    for r in R:
        target = int(r[0]) ^ int(r[1])
        for c in ("source", *R):
            prompt, options = pairs[r, c]
            direct = c == "source"
            kind = "来源" if direct else "同票" if c[0] == c[1] else "异票"
            correct = target if direct else int(c[target])
            assert correct == GOLD[R.index(r)][C.index(c)]
            row = [
                f"行{r}-列{c}",
                kind,
                "、".join(groups[:: 1 if r[0] == "0" else -1]),
                ("前者", "后者")[int(r[1])],
                *(["未报", "未报"] if direct else [votes[int(i)] for i in c]),
                groups[target],
                prompt,
                *options,
                options[correct],
            ]
            for model in LABELS:
                diff = data[model][r, c]
                pick = signed(diff)
                row.extend([options[int(pick > 0)] if pick else "未决", f"{diff:.9f}"])
            assert len(row) == len(head)
            out.writerow(row)
    return text.getvalue().encode("utf-8-sig")


def shortcuts():
    """每组可见输入必须给出相同预测。对真值求最少错题，对存档求最少不同。"""
    gold = {(r, c): int(c[int(r[0]) ^ int(r[1])]) for r in R for c in R}

    def losses(values):
        result = []
        for keep in (None, 1, 0):
            blocks = defaultdict(Counter)
            for (r, c), y in values.items():
                blocks[c, None if keep is None else r[keep]][y] += 1
            result.append(
                sum(sum(n.values()) - max(n.values()) for n in blocks.values())
            )
        return result

    assert losses(gold) == [4, 4, 4]
    for name, diffs in zip(
        LABELS, ([3, 1, 3], [0, 0, 0], [3, 3, 1], [0, 0, 0]), strict=True
    ):
        scores = {
            (v["row"], v["col"]): fsum(v["logp"][1]) - fsum(v["logp"][0])
            for v in load(name)["answers"]
            if v["col"] != "source"
        }
        choices = {k: int(signed(s) > 0) for k, s in scores.items()}
        assert losses(choices) == diffs
        hits = sum(choices[k] == v for k, v in gold.items())
        if name == "dec":
            assert hits == 12 and all(
                choices[r, c] == int(c == "11") for r, c in choices
            )
            swap = [scores[r, "01"] - scores[r, "10"] for r in R]
            assert [signed(v) for v in swap] == [-1, 1, 1, -1]
        if name == "qwen":
            assert hits == 13
        print(name, "意见题正确", hits, "忽略两项、忽略顺序、忽略指代的最少不符", diffs)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizers", action="store_true")
    ap.add_argument("--export", type=Path, help="可选，只写入一个不存在的新 CSV 文件")
    args = ap.parse_args()
    pairs = queries()
    tables = report_tables()
    print("题面和真值表与生成器一致，20 格")
    for name in FOLDERS:
        records = load(name)
        assert len(records["answers"]) == 20
        assert {(a["row"], a["col"]) for a in records["answers"]} == set(pairs)
        check_report(name, records, tables)
        if args.tokenizers:
            check_tokens(name, records, pairs)
        print(
            name,
            "索引和报告结果表已核",
            "前缀长度与两种续词词号已核" if args.tokenizers else "",
        )
    shortcuts()
    rows = export_table(pairs)
    if args.export:
        with args.export.open("xb") as f:
            f.write(rows)
    assert DETAIL.read_bytes() == rows
    print("逐题 CSV 已核，20 个输入、80 份选择与分差")
