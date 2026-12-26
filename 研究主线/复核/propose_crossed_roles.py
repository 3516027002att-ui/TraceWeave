"""开发规则。输入分段正文，无题目、页码筛选、附件、实参、目标词或模型参数。
输出带原段内地址的候选。只表示有待核查的交替用法，不认证作者的采用。
"""

from collections import defaultdict
from dataclasses import dataclass
import re

PAIR = re.compile(r"\bthe ([a-z]{3,}) ([a-z]{3,})\b", re.I)
TURN = re.compile(r"\b(?:hence|therefore|thus|consequently|accordingly)\b", re.I)


@dataclass(frozen=True, order=True)
class Site:
    row: int
    start: int
    end: int
    word: str
    head: str


def sites(parts):
    return [
        [
            Site(i, m.start(1), m.end(2), m[1].lower(), m[2].lower())
            for m in PAIR.finditer(s)
        ]
        for i, (_, s) in enumerate(parts)
    ]


def cross(parts, n=5, distance=6, *, history=True, compressed=False):
    """四处依次对应两段各自的两个位置。用词干提出交叉，先前共现独立过滤。
    compressed 只在含有候选二词组的段上计间隔，仍在原段号里交结果。
    不把中途没有识别出组的版本自动判作无关系。
    """
    if min(n, distance) < 1:
        raise ValueError("词首长度和间隔必须为正")
    grid = sites(parts)
    first = {}
    by_head = defaultdict(list)
    by_prefix = defaultdict(list)
    step = {}
    t = 0
    for i, group in enumerate(grid):
        if group or not compressed:
            t += 1
        step[i] = t
        for s in group:
            first.setdefault((s.word, s.head), i)
            by_head[s.head].append(s)
            by_prefix[s.word[:n]].append(s)

    for group in grid:
        for a in group:
            i = step[a.row]
            for c in by_head[a.head]:
                k = step[c.row]
                if k > i + 2 * distance:
                    break
                if k <= i + 1 or a.word[:n] == c.word[:n]:
                    continue
                for b in by_prefix[c.word[:n]]:
                    j = step[b.row]
                    if j >= k or j > i + distance:
                        break
                    if j <= i or k - j > distance:
                        continue
                    for d in by_prefix[a.word[:n]]:
                        last = step[d.row]
                        if last > k + distance:
                            break
                        if last <= k:
                            continue
                        tests = (
                            (a.word, b.head),
                            (c.word, d.head),
                            (b.word, a.head),
                            (d.word, a.head),
                        )
                        if history and any(
                            first.get(key, len(grid)) >= a.row for key in tests
                        ):
                            continue
                        yield a, b, c, d


def continuations(parts, proposals, n=5, distance=6):
    """只在近处提议显式推论句及其中最后一次重提。不能用作作用域裁判。"""
    for pair in proposals:
        a, b, c, d = pair
        for i in range(d.row + 1, min(len(parts), d.row + 1 + distance)):
            s = parts[i][1]
            turn = TURN.search(s)
            if not turn:
                continue
            options = [
                (
                    m.start(),
                    m.end(),
                    tuple(p for p in pair if p.word[:n] == m[0].lower()[:n]),
                )
                for m in re.finditer(r"[a-z]{3,}", s, re.I)
                if m.start() >= turn.end()
            ]
            hit = next(
                ((a0, a1, found) for a0, a1, found in reversed(options) if found), None
            )
            if hit:
                yield pair, i, hit


def repeated_ops(rows, length):
    """同序、段内操作名互异且各自都写出结果。忽略每次的实参。"""
    starts = defaultdict(list)
    for i in range(len(rows) - length + 1):
        z = rows[i : i + length]
        key = tuple(x["op"] for x in z)
        if not all(x["write"] for x in z) or len(set(key)) != length:
            continue
        for j in starts[key]:
            yield j, i, key
        starts[key].append(i)
