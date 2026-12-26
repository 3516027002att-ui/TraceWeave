"""复核论文集版 Attention Is All You Need 表 3 的 base 至 (D)，无需模型。
运行 python check_table3.py 论文集版.pdf 。依赖 PyMuPDF，仅读给定 PDF。
列名、列的性质、页码及留空时继承基线的规则来自该表，非通用抽表器。
"""
from collections import defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from sys import argv

import fitz

PDF_HASH = "d87d482d5ae7960e2e43d7dd6d21377e60e73e8fce1bf2a01aff7aca8a08c537"
COLUMNS = "N dmodel dff h dk dv Pdrop eps train PPL BLEU params".split()
INPUTS = COLUMNS[:9]


def extract(path, *, expected_hash=PDF_HASH, first_version=False):
    if sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("PDF 版本与指定版本不符")
    with fitz.open(path) as doc:
        page = doc[8]
        note = "Unlisted " + ("hyperparameter " if first_version else "") + "values are identical to those of the base model"
        if note not in " ".join(page.get_text().split()):
            raise ValueError("缺少允许继承的表注")
        lines = sorted(d["rect"].y0 for d in page.get_drawings()
                       if d["rect"].width > 350 and d["rect"].height < 1)
        words = [((x + r) / 2, y, s) for x, y, r, _, s, *_ in page.get_text("words")]
    if len(lines) != (8 if first_version else 9):
        raise ValueError("意外的表格横线数")
    rows = []
    for top, bottom in zip(lines[1:6], lines[2:7]):
        part = [w for w in words if top < w[1] < bottom]
        name, = [s for x, _, s in part if x < 140]
        data = sorted((round(y, 1), x, s) for x, y, s in part if x >= 140)
        for y, row in groupby(data, key=lambda w: w[0]):
            rows.append((name, y, [(x, s) for _, x, s in row]))
    if [k for k, _, _ in rows] != ["base"] + ["(A)"]*4 + ["(B)"]*2 + ["(C)"]*7 + ["(D)"]*4:
        raise ValueError("行分组与指定表不同")
    return rows


def recover(rows):
    centers = dict(zip(COLUMNS, (x for x, _ in rows[0][2]), strict=True))
    result = []
    for group, y, words in rows:
        fields = {}
        for x, txt in words:
            key = min(centers, key=lambda k: abs(centers[k] - x))
            if abs(centers[key] - x) > 2 or key in fields:
                raise ValueError("列定位不唯一")
            fields[key] = txt
        if not {"PPL", "BLEU"} <= fields.keys():
            raise ValueError("禁止用基线替代缺失的结果")
        if group == "base":
            base = {key: fields[key] for key in INPUTS}
        settings = {key: fields.get(key, base[key]) for key in INPUTS}
        changed = tuple(k for k in INPUTS if settings[k] != base[k])
        result.append((group, y, settings, changed, (fields["PPL"], fields["BLEU"])))
    return centers, result


def flatten(rows):
    return [(g, [s for _, s in cells]) for g, _, cells in rows]


def check(path):
    rows = extract(path)
    centers, parsed = recover(rows)
    same = defaultdict(list)
    for i, (g, y, config, changed, outcomes) in enumerate(parsed):
        same[outcomes].append(i)
        if g == "(A)":
            assert changed == ("h", "dk", "dv")
            assert int(config["h"])*int(config["dk"]) == int(config["h"])*int(config["dv"]) == 512
        if g == "(B)":
            assert changed == ("dk",)
        print(f"{i:2} {g:4} y={y:.1f}", {k: config[k] for k in changed}, outcomes)
    print("同分的不同配置", {k: ids for k, ids in same.items() if len(ids) > 1})
    assert same[("5.01", "25.4")] == [4, 6]

    # 只在内存中交换 (D) 两列的横坐标。保持每行字串及其先后次序。
    swapped = []
    for g, y, cells in rows:
        if g == "(D)":
            cells = [(centers["eps"] if x < 335 else centers["Pdrop"], t)
                     if 315 < x < 355 else (x, t) for x, t in cells]
        swapped.append((g, y, cells))
    assert flatten(rows) == flatten(swapped)
    _, altered = recover(swapped)
    assert parsed[:-4] == altered[:-4]
    assert all(a[3] != b[3] and a[4] == b[4] for a, b in zip(parsed[-4:], altered[-4:]))
    print("构造对照中相同的字串，变化的是四次操作的对象")
    print("各行发生变化的输入列集合共", len({p[3] for p in parsed[1:]}), "种")


if __name__ == "__main__":
    if len(argv) != 2:
        raise SystemExit("用法  python check_table3.py 论文集版.pdf")
    check(Path(argv[1]))
