"""梁文的四份局部等计数版本。仅读首层第 0 头，双精度参考计算。
python -B -X utf8 check_quote_head.py 梁文定版.html [Qwen3.5-0.8B-Base目录]
依赖与 check_xiao_head.py 相同。原文、接法与定版核引见 check_quote_switches.py。
"""

import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from hashlib import sha256
from check_xiao_head import (
    first_head_slice,
    MODEL,
    prepare,
    windows,
    direct,
    np,
    Tokenizer,
    delta,
)
from check_quote_switches import walks, read_bits, joints
from check_open_questions import paragraphs
from check_first_head import run_local

norm = np.linalg.norm
MASKS = (0, 6, 3, 5)
PAIRS = tuple(combinations(range(4), 2))


def load(path, folder):
    tp = folder / "tokenizer.json"
    assert (
        sha256(tp.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tk = Tokenizer.from_file(str(tp))
    ps = paragraphs(path, "2027137")
    s = tuple(tk.encode(ps[2], add_special_tokens=False).ids)
    g = joints(s)
    vs = {read_bits(s, g, w): w for w in walks(s, 4)}
    assert set(vs) == set(MASKS)
    ids = np.array([vs[i] for i in MASKS])
    assert ids.shape == (4, 97)
    assert (
        sha256(ids.astype("<i4").tobytes()).hexdigest()
        == "0c28f38b1963f51074ae0fbaee6f65dc71fb02a59996de2954c7718fd132f501"
    )
    w, size, digest = first_head_slice(folder, ids)
    assert size == (68, 934918)
    assert digest == "97416cbbfddd0354a451c4e668c484f04ef740fd8faff69dc45047d585155362"
    local = prepare(w)
    win = [windows(x) for x in ids]
    assert all(Counter(row) == Counter(win[0]) for row in win)
    cache = {k: local(k) for k in dict.fromkeys(win[0])}
    seq = [[cache[x] for x in row] for row in win]
    outputs = np.array([run_local(row) for row in seq])
    errors = [np.max(abs(outputs[k] - direct(ids[k], w))) for k in range(4)]
    assert max(errors) < 2e-17
    print("双实现最大绝对差", max(errors))
    return tk, ids, g, win, seq, outputs


def box(steps, bound):
    """仅从最后几步和总输入能量给球，任何许可入口都须在范围内。"""
    center = run_local(steps)[-1]
    r = steps[-1][2]
    for a, b, q, k, v in reversed(steps):
        r = a * (r - b * k * (k @ r))
    return center, bound * norm(r)


def gap(centers, labels, radii=(0,) * 4):
    diff, within = [], []
    for i, j in PAIRS:
        d = norm(centers[i] - centers[j])
        rr = radii[i] + radii[j]
        if labels[i] != labels[j]:
            diff.append(d - rr)
        else:
            within.append(d + rr)
    return float(min(diff)), float(max(within))


def sorted_slots(tk, ids, group, win, seq, outputs):
    bound = np.sqrt(sum(b * (v @ v) for _, b, _, _, v in seq[0]))
    print("共同模长上限", bound)
    assert all(0 < a <= 1 and 0 < b <= 1 and norm(k) <= 1 for a, b, q, k, v in seq[0])
    readings = []
    for j, (a, b, h) in enumerate(group):
        bits = [(m >> j) & 1 for m in MASKS]
        for t in (a, b):
            assert all(row.count(win[0][t]) == 1 for row in win)
            at = [row.index(win[0][t]) for row in win]
            y = np.array([outputs[i, p] for i, p in enumerate(at)])
            full, within = gap(y, bits)
            assert full > within
            rows = []
            # 用所有出边，不用哪个词效果最好来决定是否报告。
            for steps in range(h - 2, min(at) + 2):
                centers, radii = zip(
                    *(
                        box(seq[i][p - steps + 1 : p + 1], bound)
                        for i, p in enumerate(at)
                    ),
                    strict=True,
                )
                assert all(
                    norm(u - c) <= r + 2e-17
                    for u, c, r in zip(y, centers, radii, strict=True)
                )
                raw = gap(centers, bits)
                certified = gap(centers, bits, radii)
                rows.append((steps, *raw, *certified))
                if certified[0] > certified[1]:
                    break
            # 短于能看见左侧区别的长度就必须重合。首次看见时逐组分开。
            assert rows[0][1] == rows[0][2] == 0
            assert rows[1][1] > 0 and rows[1][2] == 0
            steps, _, _, lower, upper = rows[-1]
            assert lower > upper and lower <= full + 2e-17 and upper >= within - 2e-17
            readings.append((t, steps))
            print(
                "原位、词、各版地址、异组最小、同组最大、短段比、过界步数、下上界",
                t,
                tk.decode([ids[0, t]]),
                at,
                *(f"{x:.7g}" for x in (full, within, rows[1][1] / full)),
                steps,
                f"{lower:.7g}",
                f"{upper:.7g}",
            )
    assert readings == [(4, 4), (21, 5), (9, 4), (26, 4), (17, 7), (39, 8)]


def tail(seq, outputs):
    all_equal = np.all(outputs == outputs[0], axis=(0, 2))
    assert 1 + np.flatnonzero(~all_equal)[-1] == 48
    logs = []
    for i, j in PAIRS:
        ds, bound = delta(seq[i], seq[j])
        assert np.max(abs(outputs[i] - outputs[j] - ds)) < 2e-17
        logs.append(bound)
    for i in (39, 57, 71, 96):
        print("共同后文，位置和六对中最大界", i, f"{max(row[i] for row in logs):.6g}")
    assert max(row[57] for row in logs) < 3.2e-42


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    args = load(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else MODEL)
    sorted_slots(*args)
    tail(args[-2], args[-1])
    print("OK")
