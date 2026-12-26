"""同版三张成图的一个读法。仅开发材料。无模型或 R 执行。
python -B -X utf8 check_hu_display.py manuscript.pdf [manuscript.rmd]
python -B -X utf8 check_hu_display.py manuscript.rmd
"""
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from pathlib import Path
import re
from sys import argv

import fitz

from check_hu import checked

# 单位为 PDF 点。只对给定版本有效。颜色仅按同页色块认领。
EPS = .1


def mid(box):
    return fitz.Point((box[0]+box[2])/2, (box[1]+box[3])/2)


def legend(words, items):
    # 用方形色块同行的第一项文字给颜色命名。既不要求 Yes，也不指定颜色。
    out = {}
    for i, r in enumerate(items):
        b = r["rect"]
        if (r["type"] != "f" or len(r["items"]) != 1 or b.width < 3
                or b.width > 15 or abs(b.width-b.height) > EPS):
            continue
        choices = [w for w in words if 0 < w[0]-b.x1 < 10
                   and abs(mid(w).y-mid(b).y) < b.height/2]
        if choices:
            w = min(choices, key=lambda w: w[0])
            assert r["fill"] not in out
            out[r["fill"]] = (w[4], i, w[:4])
    return out


def axes(box, words, items):
    bars = [(i, r["rect"].x0) for i, r in enumerate(items) if r["type"] == "s"
            and (r["dashes"] or "").startswith("[ ") and r["rect"].width < EPS
            and abs(r["rect"].y0-box.y0) < EPS and abs(r["rect"].y1-box.y1) < EPS
            and box.x0 < r["rect"].x0 < box.x1]
    if len(bars) != 1:
        return
    # 由左右刻度线性插值找零点。合字且不能读成单个数的标签跳过。
    marks = []
    for w in words:
        if box.x0 < mid(w).x < box.x1 and 0 <= w[1]-box.y1 < 4:
            try:
                marks.append((float(w[4].replace("−", "-")), mid(w).x))
            except ValueError:
                continue
    if len(marks) < 2:
        return
    a, b = min(marks)
    c, d = max(marks)
    if not a <= 0 < c or b >= d:
        return
    def pixel(t):
        return b+(t-a)*(d-b)/(c-a)
    if max(abs(pixel(t)-x) for t, x in marks+[ (0, bars[0][1]) ]) < EPS:
        return bars[0]


def caption(pg):
    body = " ".join(pg.get_text().split())
    # 只拿图号和各分图的文字，供在两份记录之间寻址及对照。
    cap = re.search(r"\bFigure (\d+)\.\s*(.+)", body)
    if not cap:
        return None, {}
    blocks = re.split(r"\(([A-Z])\)\s+", cap[2])
    return int(cap[1]), dict(zip(blocks[1::2], blocks[2::2], strict=True))


def side(r, axis, eps):
    # 只给远离轴的实画部分赋侧别。极窄的跨界片保留为待定。
    lo, hi = r.x0-axis, r.x1-axis
    if lo < -eps and hi <= eps:
        return "<"
    if hi > eps and lo >= -eps:
        return ">"
    return "?"


def proposal(pdf, eps=EPS):
    out = {}
    with fitz.open(checked(pdf, 1)) as doc:
        for pg in doc:
            fig, captions = caption(pg)
            if not captions:
                continue
            ds, words = pg.get_drawings(), pg.get_text("words")
            names = legend(words, ds)
            panes = []
            for i, item in enumerate(ds):
                b = item["rect"]
                if item["type"] != "fs" or item["fill"] != (1, 1, 1):
                    continue
                tags = [w[4] for w in words if re.fullmatch("[A-Z]", w[4]) and mid(w) in b]
                if len(tags) == 1 and tags[0] in captions:
                    panes.append((tags[0], b))
            for j, bg in enumerate(ds):
                b = bg["rect"]
                if bg["type"] != "f" or bg["fill"] != (1, 1, 1) or len(bg["items"]) != 1:
                    continue
                mark = axes(b, words, ds)
                if not mark:
                    continue
                number, x = mark
                labels = [k for k, frame in panes if b in frame]
                if not labels:
                    continue
                tag, = labels
                for i, r in enumerate(ds):
                    if (r["type"] != "f" or r["fill"] not in names
                            or len(r["items"]) == 1 or r["rect"] not in b):
                        continue
                    v, square, address = names[r["fill"]]
                    row = (pg.number+1, j, number, round(r["rect"].y1, 2))
                    key = (fig, tag)
                    entry = out.setdefault(key, (captions[tag], defaultdict(list)))[1]
                    entry[row].append((v, side(r["rect"], x, eps), i, square, address))
    return out


def inspect_pdf(data):
    # 不预置图名、正向、左侧或右侧的答案。单侧和不确定片分开。
    result = {}
    for key, (cap, blocks) in data.items():
        vals = defaultdict(set)
        for spans in blocks.values():
            for name, direction, *_ in spans:
                if direction != "?":
                    vals[name].add(direction)
        assert len(vals) == 2 and all(len(s) == 1 for s in vals.values())
        table = {v: next(iter(ds)) for v, ds in vals.items()}
        assert len(set(table.values())) == 2
        result[key] = table
        print("分图", key, "分栏数", len({r[:3] for r in blocks}), "行数", len(blocks),
              "图例与侧别", table, "双侧", sum(
                  {s[1] for s in row} == {"<", ">"} for row in blocks.values()))
    return result


def source(rmd):
    # 从所有定义到被选中的表达式，形状只适用本版的三次布局。
    src = [""] + checked(rmd, 0).read_text(encoding="utf8").splitlines()
    defs, used = {}, {}
    for n, s in enumerate(src):
        active = s.partition("#")[0]
        m = re.search(r"fill = (?:after_)?stat\(x ([<>]) 0\)", active)
        if not m:
            continue
        name = next(re.match(r"(\w+) <- ", line)[1] for line in src[:n][::-1]
                    if re.match(r"(\w+) <- ", line))
        assert name not in defs
        lines = " ".join(line.partition("#")[0].strip() for line in src[n:n+12])
        assert "geom_vline(xintercept = 0" in lines
        assert "scale_fill_manual(values = c('skyblue', 'gray80')," in lines
        assert "breaks = c(TRUE, FALSE)" in lines
        labels = re.search(r'labels = c\("(\w+)", "(\w+)"\)', lines)
        assert labels
        defs[name] = n, {labels[1]: m[1], labels[2]: "<" if m[1] == ">" else ">"}
    for n, s in enumerate(src):
        if "plot_annotation(tag_levels = 'A')" not in s.partition("#")[0]:
            continue
        begin = n
        while src[begin-1].rstrip().endswith("+"):
            begin -= 1
        chunk = next(line for line in src[:n][::-1] if line.startswith(chr(96)*3+"{r "))
        fig = int(re.search(r'\(ref:fig(\d+)-caption\)', chunk)[1])
        if "design = design" in s:
            assert src[n-4:n-1] == ['design <- "', '  1234', '  5678']
        else:
            assert "byrow = TRUE" in s
        objs = " ".join(src[begin:n+1]).split("plot_annotation")[0].split("+")
        assert not objs[-1].strip()
        for t, obj in enumerate(objs[:-1]):
            o = obj.strip()
            if o in defs:
                k = (fig, chr(65+t))
                assert k not in used and defs[o][0] < n
                used[k] = n, o, *defs[o]
    not_drawn = sorted(set(defs)-{s[1] for s in used.values()})
    print("源码中的规则数", len(defs), "三个布局中采用", len(used))
    print("选中", [(k, v[2], v[0]) for k, v in used.items()])
    print("不在三次布局中的定义行", sorted(defs[s][0] for s in not_drawn))
    assert len(defs) == 15 and len(used) == 8
    assert sorted(defs[s][0] for s in not_drawn) == [861, 1061, 1346, 1582, 1602, 1736, 1871]
    return used


def audit(data, pdf):
    rows = [row for _, blocks in data.values() for row in blocks.values()]
    assert len(data) == 8 and len(rows) == 76
    assert sum(len(row) for row in rows) == 137
    status = Counter(tuple(sorted(s[1] for s in row)) for row in rows)
    print("所有行", status)
    assert status["<", ">"] == 60 and sum("?" in k for k in status) == 1
    group = Counter()
    for k, (cap, blocks) in data.items():
        m = re.search(r"of (?:the )?(RT|d-prime) differences", cap)
        assert m, cap
        group[m[1], pdf[k]["Yes"]] += 1
    print("图注中测量名和 Yes 所在侧", group)
    assert group == {("RT", "<"): 4, ("d-prime", ">"): 4}
    keys = sorted(pdf)
    # 只交换同图中的两份完整记录。检查按位置猜测在交换后有没有跟随。
    def guess(k):
        return "<" if (ord(k[1])-65) % 2 == 0 else ">"
    assert all(guess(k) == pdf[k]["Yes"] for k in keys)
    changed = Counter()
    for a, b in combinations(keys, 2):
        if a[0] == b[0]:
            changed[(guess(a) != pdf[b]["Yes"])+(guess(b) != pdf[a]["Yes"])] += 1
    assert changed == {0: 2, 2: 6}
    print("只交换同图两项记录后，原位置规则错误项数及次数",changed)


def compare(data, pdf, used):
    """只改交接时附送的地址。图内排列已冻结，两法必须共用同一份配对。"""
    keys = sorted(pdf)
    complete = {k for k, (_, block) in data.items()
                if all({s[1] for s in row} == {"<", ">"} for row in block.values())}
    extra = set(keys)-complete
    assert extra == {(1,"C"),(2,"C"),(2,"D"),(3,"G")}
    groups = [[k for k in keys if k[0] == i] for i in sorted({x[0] for x in keys})]
    links = []
    for order in product(*(permutations(g) for g in groups)):
        pi = dict(zip(keys, (k for g in order for k in g), strict=True))
        correct = {k for k in keys if pdf[k] == used[pi[k]][-1]}
        links.append((pi, correct))
    def scores(keep):
        return {(len(c),len(c & complete),len(c & extra))
                for pi,c in links if all(pi[k]==k for k in keep)}
    def bounds(s):
        return tuple((min(a), max(a)) for a in zip(*s))
    print("保留图号，配对数",len(links),"宽、严、差",bounds(scores([])))
    assert len(links)==96 and bounds(scores([]))==((0,8),(0,4),(0,4))
    fixed = [(1,"C"),(2,"C"),(3,"G")]
    print("多保留的三个地址", fixed, "宽、严、差",bounds(scores(fixed)))
    assert bounds(scores(fixed))==((6,8),(2,4),(4,4))
    # 限于核对单个真实地址。部分匹配可确定差值，仍不必确定总分。
    for mode in ("delta","all"):
        for r in range(9):
            good=[]
            for keep in combinations(keys,r):
                a = scores(keep)
                if len({x[2] if mode=="delta" else x[0] for x in a})==1:
                    good.append(keep)
            if good:
                break
        print(mode,"本例最少保留地址数",r,"等价可选组数",len(good))
        assert r == (3 if mode=="delta" else 4)


def main():
    if len(argv) == 2 and Path(argv[1]).suffix.lower() == ".rmd":
        source(Path(argv[1]))
        print("OK")
        return
    data = proposal(Path(argv[1]))
    pdf = inspect_pdf(data)
    audit(data, pdf)
    if len(argv) == 3:
        used = source(Path(argv[2]))
        assert {k: v[-1] for k, v in used.items()} == pdf
        compare(data, pdf, used)
        print("分别只读图和只读代码，八个对应项的非零侧别一致")
    print("OK")


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2,3):
        raise SystemExit(__doc__)
    main()
