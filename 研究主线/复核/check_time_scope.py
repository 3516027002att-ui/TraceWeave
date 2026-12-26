"""A Fine Is a Price 的范围诊断。python -B -X utf8 check_time_scope.py fine.pdf cache.conllu [--bound]
先查冻结的原文提议和句法缓存。例句本身和改写都已知。可选只读首层第 0 头的上界。
"""

import argparse
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

from propose_time_use import inputs, pair, scan
from trace_address import read

MODEL = Path(
    "D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
)
CACHE = "632c608f578e1b41c21ee5007a6c2e421a3e28cb4351623c2e88d030fc163d47"
PLAN = "2e3316ce0026c8dedcb07677275441de49849b961a0a7d0b7247403a6f12bfd2"


def check_cache(raw, lines):
    assert sha256(raw).hexdigest() == CACHE
    parts = raw.decode().split("# entry = ")[1:]
    assert len(parts) == len(lines) == 10
    for part, ((page, start), offset, original) in zip(parts, lines, strict=True):
        points = part.splitlines()
        assert points[0] == f"{page} {start} {offset}"
        assert " ".join(p[9:] for p in points if p.startswith("# text = ")) == original
        print((page, start, offset), sum(p.startswith("# text = ") for p in points))
        words = {}
        for row in points[1:]:
            if row.startswith("# sent_id"):
                words = {0: "ROOT"}
            if row and row[0].isdigit():
                fields = row.split("\t")
                words[int(fields[0])] = fields[1]
        # 仅在原解析为单句时展示相关依存。原始输出仍含全部项目及错切。
        if part.count("# sent_id") == 1:
            for row in points[1:]:
                if row and row[0].isdigit():
                    num, word, _, pos, _, _, head, dep, *_ = row.split("\t")
                    if word.lower() in (
                        "week day specific same depends coming times separate occurrence "
                        "increase cost almost if not only one daily".split()
                    ):
                        print(num, word, pos, dep, head, words[int(head)])


def versions(page):
    def edit(a, b):
        assert page.count(a) == 1
        return page.replace(a, b)

    yield "原句", page
    yield "周", edit("on the same day", "in the same week")
    yield "异日", edit("on the same day", "on a different day")
    yield "指回", edit("on the same day", "on that day")
    preposed = edit(
        "The cost that a parent", "On a specific day, the cost that a parent"
    )
    assert preposed.count("late on a specific day") == 1
    yield "前置", preposed.replace("late on a specific day", "late")
    yield "去否定", edit("is not the only one", "is the only one")
    yield "省去", edit(" on the same day.", ".")
    yield "周一", edit("on a specific day", "on a specific Monday")
    # 读过原版输出后增加的单词位对照，未重做句法或白盒读取。
    yield "次日", edit("on the same day", "on the next day")


def inspect(pages, tok):
    data = {}
    for name, text in versions(pages[12]):
        e = tok.encode(text, add_special_tokens=False)
        end = text.index(" So there may")
        ix = [
            i for i, (start, stop) in enumerate(e.offsets) if start < end and stop > 260
        ]
        assert tok.decode(e.ids[ix[0] : ix[-1] + 1]).strip() == text[260:end]
        cases = scan(pages[:12] + [text] + pages[13:])
        matches = pair(cases)
        linked = [
            (g, h) for g, h in matches if g.key == (5, 1966) and h.key == (13, 260)
        ]
        tags = [v[3] for h in cases if h.key == (13, 260) for v in h.tags]
        kept = any(
            key == (13, 260) and rel == 1 for key, rel, _ in inputs(cases, matches)
        )
        print(
            name,
            "词位",
            ix[0],
            ix[-1] + 1,
            tags,
            "配对总数",
            len(matches),
            "仍相连",
            bool(linked),
            "带出下一句",
            kept,
        )
        data[name] = e.ids[: ix[-1] + 1]
    assert [
        i
        for i, (x, y) in enumerate(zip(data["原句"], data["次日"], strict=True))
        if x != y
    ] == [86]
    return data


def bound(data, folder):
    """仅用嵌入、局部门及向量的范数。初态在本页起始清零。没有读出实际输出。"""
    import numpy as np
    from check_first_head import prepare, windows
    from check_xiao_head import first_head_slice

    ids = np.array([data[k] for k in ("原句", "周一", "异日")])
    assert ids.shape == (3, 106)
    assert list(np.flatnonzero(ids[0] != ids[1])) == [73]
    assert list(np.flatnonzero(ids[0] != ids[2])) == [85, 86]
    digest = sha256(ids.astype("<i4").tobytes()).hexdigest()
    assert digest == "49545350fb2c7dfd66c2c25d4629914a86813e89ee738378119065713a99121f"
    print("三个页前缀", digest)
    weights, size, checksum = first_head_slice(folder, ids)
    assert size == (74, 947206)
    assert (
        checksum == "06fec7dabece297cc14a735676fdf5aacda5ee102c82ddc064d6987b2995dd97"
    )
    local = prepare(weights)
    orders = [windows(row) for row in ids]
    values = {win: local(win) for win in dict.fromkeys(sum(orders, []))}
    steps = [[values[win] for win in row] for row in orders]

    def energy(row):
        e = 0.0
        for a, b, q, k, v in row:
            assert 0 < a <= 1 and 0 < b <= 1
            assert np.linalg.norm(k) <= 1 and np.linalg.norm(q) <= 1 / np.sqrt(128)
            e = a * a * e + b * (v @ v)
        return np.sqrt(e)

    for row, last, times in (
        (1, 76, (85, 86, 87, 90, 97, 101, 104)),
        (2, 89, (90, 97, 101, 104)),
    ):
        assert max(i for i in range(106) if steps[0][i] is not steps[row][i]) == last
        gap = sum(energy(steps[k][: last + 1]) for k in (0, row))
        print("末个变化窗口", last, "两个状态范数之和的上界", gap)
        carry = 1.0
        limits = {}
        for t in range(last + 1, 106):
            a, _, q, _, _ = steps[0][t]
            carry *= a
            limits[t] = gap * carry * np.linalg.norm(q)
            if t in times:
                limit = limits[t]
                print(
                    "读点、门乘积、差的上界、能否据上界排除稳辨",
                    t,
                    f"{carry:.8g}",
                    f"{limit:.8g}",
                    bool(limit < 2e-6),
                )
        start = 85 if row == 1 else 97
        joint = np.linalg.norm([v for t, v in limits.items() if t >= start])
        assert joint < (5e-22 if row == 1 else 2e-19)
        print("从该处至第二句末拼接的上界", start, f"{joint:.8g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--bound", action="store_true")
    args = ap.parse_args()
    plan = Path(__file__).with_name("同一次与汇总-读句法和头以前.md")
    assert sha256(plan.read_bytes()).hexdigest() == PLAN
    pages = read(args.pdf)
    cases = scan(pages)
    check_cache(args.cache.read_bytes(), inputs(cases, pair(cases)))
    path = args.model / "tokenizer.json"
    assert (
        sha256(path.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    data = inspect(pages, Tokenizer.from_file(str(path)))
    if args.bound:
        bound(data, args.model)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请启用断言")
    main()
