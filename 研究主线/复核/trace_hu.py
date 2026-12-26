"""对一个指定开发稿做两项小检验。使用 check_hu.py 的版本与源码限制。
python -B trace_hu.py manuscript.rmd manuscript.pdf
仅给出成稿时，用 python -B trace_hu.py manuscript.pdf 单独查看提议。
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize

import fitz
from check_hu import INLINE, checked, contrasts


def pdf_text(path):
    # 这份双盲稿的版面。丢弃页眉与左侧印刷行号，不能直接用作页内 token 坐标。
    with fitz.open(checked(path, 1)) as doc:
        return " ".join(normalize("NFKC", w[4]) for page in doc for w in page.get_text("words")
                        if w[1] > 55 and w[0] > 65)


def words(s):
    s = INLINE.sub(r"@@\1@@", s)
    s = s.replace("median_{diff}", "mediandiff").replace("d'", "d").lower()
    return re.findall(r"@@\w+@@|[a-z]+|[-−]?\d+(?:\.\d+)?", s)


def masked(seq):
    return tuple(w if w.isalpha() else "#" for w in seq)


def hits(x, pat):
    return [i for i, w in enumerate(x) if w == pat[0] and x[i:i+len(pat)] == pat]


def align(src, text):
    # 以句段的普通词和数字占位符对齐。模板名字、数字大小和页码不参与匹配。
    full = words(text)
    mask = masked(full)
    bindings = {}
    for ln, line in enumerate(src):
        if not INLINE.search(line):
            continue
        clean = re.sub(r"\\@ref\([^)]+\)", "0", line)
        orig = words(clean)
        seq = masked(orig)
        starts = hits(mask, seq)
        if len(starts) != 1:
            raise ValueError(f"第 {ln} 行无法唯一对齐 {starts}")
        for i, item in enumerate(orig):
            if item.startswith("@@"):
                j = starts[0] + i
                name = item[2:-2]
                definitions = [k for k, s in enumerate(src[:ln]) if s.startswith(name + " <-")]
                assert len(definitions) == 1 and name not in bindings
                assert not full[j].isalpha()
                bindings[name] = (ln, definitions[0], seq, i, j)
    assert len(bindings) == len({v[-1] for v in bindings.values()}) == 51
    print("五段各自唯一匹配，表达式数", Counter(row[0] for row in bindings.values()))
    # 这里测的是文本指纹。所有数字内容已用相同占位符遮住。
    for left, right in [(1, 1), (3, 3), (4, 4), (6, 6), (7, 7), (8, 0), (0, 8)]:
        counts = Counter()
        for name, (ln, _, seq, i, j) in bindings.items():
            start = max(i - left, 0)
            possible = [pos+i-start for pos in hits(mask, seq[start:i+right+1])]
            assert j in possible
            counts[len(possible)] += 1
        print("窗口", left, right, "唯一匹配", counts[1], "总数", counts.total())
    # 针对四个重复的原文位置。仅读成稿的前文作用域，源文件条件另取。
    def condition(i):
        for k in range(i-1, -1, -1):
            if mask[k] in ("match", "nonmatch") and mask[k+1] == "trials":
                return ("M" if mask[k] == "match" else "NM"), i-k
        return None, None
    ambiguous = {}
    for name, (ln, decl, seq, i, j) in bindings.items():
        choices = [k+6 for k in hits(mask, seq[i-6:i+7])]
        if len(choices) == 1:
            continue
        match = re.search(r"\$Match == '(\w+)'", src[decl])
        assert match and len(choices) == 2
        assert [c for c in choices if condition(c)[0] == match[1]] == [j]
        ambiguous[j] = choices
        print(full[j], "模板", name, "可混", [full[c] for c in choices],
              "成稿读到的试次与回查距离", condition(j), "模板定义行", decl)
    assert len(ambiguous) == 4
    # 改变第七项中偶然区分两处的那个词，保持另一边不变。重查文本指纹。
    for j, pair in ambiguous.items():
        other = next(x for x in pair if x != j)
        diff = [s for s in (-7, 7) if mask[j+s] != mask[other+s]]
        assert len(diff) == 1
        s = diff[0]
        edited = mask[:j+s] + (mask[other+s],) + mask[j+s+1:]
        assert edited[j-7:j+8] == edited[other-7:other+8]
        assert condition(j)[0] != condition(other)[0]
    return bindings


@dataclass(frozen=True)
class Record:
    offset: int
    kind: str
    role: str
    displayed: str
    positive: int  # 以万分之一为单位，假定零点没有概率质量


EFFECT = re.compile(
    r"(?P<label>\b(?:the )?(?:effect|difference)(?: between these (?:two )?effects)?)"
    r"\s+\(median\s*=\s*(?P<med>-?\d+(?:\.\d+)?), 95% HDI \[[^\]]+\]\)"
    r" has an? (?P<p>\d+\.\d\d)% probability of being (?P<s>positive|negative) \((?P<op>[<>]) 0\)",
    re.I,
)
KIND = re.compile(r"\bd[’']|\bd prime|\bRTs\b|\breaction times\b", re.I)
ROLE = re.compile(r"\bself\b|\bother\b", re.I)


def extract(text):
    # 为该文的英文用词建立的局部读法。在并列、否定、引用等句子中可能失效。
    for m in EFFECT.finditer(text):
        before = text[:m.start()]
        kind = list(KIND.finditer(before))[-1].group(0).lower()
        kind = "d" if kind.startswith("d") else "rt"
        role = ("interaction" if "between" in m["label"].lower()
                else list(ROLE.finditer(before))[-1].group(0).lower())
        assert (m["s"] == "positive") == (m["op"] == ">")
        count = int(m["p"].replace(".", ""))
        yield Record(m.start(), kind, role, m["med"], count if m["op"] == ">" else 10000 - count)


def margin(i, j, target):
    # 等价于 max(0, p_i-p_j) <= r <= 1-max(0,p_j-p_i)，均以万分数表示。
    gap = target.positive - i.positive + j.positive
    return min(gap, 10000-gap)


def witness(i, j, target):
    # 对符号观测的充分性作独立构造。先让正号集合嵌套，余量放到同号格。
    x, y = i.positive, j.positive
    rows = [(max(x-y, 0), 1, -1), (max(y-x, 0), -1, 1)]
    left = target.positive - rows[0][0]
    for n, sign in [(min(x, y), 1), (10000-max(x, y), -1)]:
        k = min(left, n)
        rows.extend([(k, sign+F(1, 4), sign), (n-k, sign-F(1, 4), sign)])
        left -= k
    assert left == 0 and all(w >= 0 for w, _, _ in rows)
    assert sum(w for w, a, b in rows) == 10000
    assert sum(w for w, a, b in rows if a > 0) == x
    assert sum(w for w, a, b in rows if b > 0) == y
    assert sum(w for w, a, b in rows if a > b) == target.positive


def together(ab, cd, t, u):
    # 局部检查之后只剩两个比较。若无向边不重复，它们构成森林。
    # 同一对重复次序必须给同一概率。反向时零点无质量则和为 1。
    if ab == cd:
        return t.positive == u.positive
    if ab == cd[::-1]:
        return t.positive + u.positive == 10000
    return True


def propose(text):
    items = list(extract(text))
    singles = [x for x in items if x.role != "interaction"]
    targets = [x for x in items if x.role == "interaction"]
    assert len(singles) == 4 and len(targets) == 2
    print("成稿提议的六个记录", [(x.kind, x.role, x.displayed, x.positive) for x in items])
    options = [list(permutations(singles, 2)) for _ in targets]
    for t, loc in zip(targets, options, strict=True):
        for a, b in loc:
            if margin(a, b, t) >= 0:
                witness(a, b, t)
    gaps = [abs(margin(a, b, t)) for a, b in options[0] for t in targets]
    print("最小边界距离，万分数", min(gaps))
    assert min(gaps) > 1.5
    for reuse in (True, False):
        pool = [z for z in product(*options) if reuse or len(set(z[0]+z[1])) == 4]
        locally = [z for z in pool if all(margin(*ab, t) >= 0 for ab, t in zip(z, targets, strict=True))]
        feasible = [z for z in locally if together(*z, *targets)]
        homogeneous = [z for z in feasible if all(a.kind == b.kind for a, b in z)]
        linked = [z for z in homogeneous if all(a.kind == t.kind for (a, _), t in zip(z, targets, strict=True))]
        counts = list(map(len, (pool, locally, feasible, homogeneous, linked)))
        print("允许跨目标复用" if reuse else "每项恰用一次", counts)
        assert counts == ([144, 42, 35, 2, 1] if reuse else [24, 7, 7, 2, 1])
        if not reuse:
            for source in singles:
                keep = [z for z in homogeneous if any(source in ab and t.kind == source.kind
                        for ab, t in zip(z, targets, strict=True))]
                assert keep == linked
    result = {t.kind: (a.role, b.role) for (a, b), t in zip(linked[0], targets, strict=True)}
    nearest = {}
    for t in targets:
        left = [x for x in singles if x.offset < t.offset][-2:]
        assert len(left) == 2 and all(a.kind == t.kind for a in left)
        nearest[t.kind] = tuple(x.role for x in left)
    assert nearest == result
    print("前两项按出现次序，原稿", nearest)
    # 只对抽出的记录做次序替换，另行检查整段语言改写是否等义。
    for t in targets:
        chosen = [x for x in singles if x.kind == t.kind]
        assert len(chosen) == 2
        for order in permutations(chosen):
            allowed = [(a.role, b.role) for a, b in permutations(order) if margin(a, b, t) >= 0]
            assert allowed == [result[t.kind]]
            assert ((tuple(x.role for x in order) == allowed[0]) == (order[0] == chosen[0]))
        # 去掉概率，只看原文报告的中位数符号及角色，次序启发式也会成功。
        same_sign = [(a.role, b.role) for a, b in permutations(chosen)
                     if (F(a.displayed) - F(b.displayed)) * F(t.displayed) > 0]
        assert same_sign == [result[t.kind]]
    print("换两项出现顺序，按出现次序失败。按概率约束或按中位数差的符号在这两组都成功")
    return result


def from_code(src):
    # 核查用的代码列与行段已选定。只解读这个文件的列名和列选择。
    found = {}
    for first, last, sel in [(1249, 1260, 1373), (1519, 1530, 1613)]:
        operations, selected = contrasts(src, first, last, sel)
        pair = operations[selected[-1]]
        assert pair == tuple(selected[:2])
        records = []
        for parent in pair:
            x, y = [tuple(s.split("_")) for s in operations[parent]]
            assert len(x) == len(y) == 3 and x[0:2] == y[0:2]
            assert (x[2], y[2]) == ("Good", "Neutral")
            records.append((x[0], x[1].lower()))
        assert records[0][0] == records[1][0]
        kind = {"dprime": "d", "M": "rt"}[records[0][0]]
        found[kind] = tuple(item[1] for item in records)
    return found


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3):
        raise SystemExit("请启用断言。用法 trace_hu.py [manuscript.rmd] manuscript.pdf")
    rendered = pdf_text(Path(argv[-1]))
    proposal = propose(rendered)
    print("成稿候选的相减顺序", proposal)
    if len(argv) == 3:
        src = [""] + checked(Path(argv[1]), 0).read_text(encoding="utf-8").splitlines()
        actual = from_code(src)
        assert proposal == actual
        print("写作源文件中的操作数顺序", actual)
        align(src, rendered)
