import json
from pathlib import Path

BASE = Path("base.json")
TARGET = Path("cases.json")

with BASE.open("r", encoding="utf-8") as f:
    base = json.load(f)

if not isinstance(base, list) or len(base) != 81:
    raise ValueError(f"base.json 顶层应为长度81数组，实际={type(base).__name__}:{len(base) if isinstance(base, list) else 'NA'}")

for idx, row in enumerate(base):
    if not isinstance(row, list) or len(row) != 7:
        raise ValueError(f"第{idx}项不是长度7数组")
    if not isinstance(row[4], str):
        raise ValueError(f"第{idx}项原文字段不是字符串")
    if not isinstance(row[5], int) or not isinstance(row[6], int):
        raise ValueError(f"第{idx}项起点终点不是整数")

orig = base[0][4]
for i in range(9):
    row = base[i]
    if row[0] != "site" or row[1] != i:
        raise ValueError(f"第{i}项类型或序号异常: {row[0]!r}, {row[1]!r}")
    if row[4] != orig:
        raise ValueError(f"第{i}项原文与前9项原文不一致")

for idx in range(9, 81):
    row = base[idx]
    if row[0] != "ask":
        raise ValueError(f"第{idx}项类型异常: {row[0]!r}")
    if not row[4].startswith(orig):
        raise ValueError(f"第{idx}项不以原文作为前缀")

token = "0.08"
positions = []
cursor = 0
n_orig = len(orig)
while True:
    j = orig.find(token, cursor)
    if j < 0:
        break
    before_ok = (j == 0) or (not orig[j - 1].isdigit())
    after = j + len(token)
    after_ok = (after == n_orig) or (not orig[after].isdigit())
    if before_ok and after_ok:
        positions.append(j)
    cursor = j + 1

if len(positions) != 9:
    raise ValueError(f"完整0.08应为9处，实际{len(positions)}处: {positions}")

for i in range(9):
    row = base[i]
    s, e = row[5], row[6]
    if s != positions[i] or e != positions[i] + 4 or row[4][s:e] != token:
        raise ValueError(
            f"第{i}项区间[{s},{e})与第{i}处完整0.08"
            f"[{positions[i]},{positions[i] + 4})不一致"
        )

layouts = [list(range(9)), [4, 0, 6, 1, 8, 3, 7, 5, 2]]
version_specs = []
for e in range(2):
    for b in range(2):
        for t in range(4):
            for g in range(3):
                version_specs.append((e, b, t, g))
if len(version_specs) != 48:
    raise ValueError(f"版本数应为48，实际{len(version_specs)}")

cases = {}
for k, (e, b, t, g) in enumerate(version_specs):
    key = f"{k:03d}"
    layout = layouts[e]
    replacements = []
    for i in range(9):
        x, y = divmod(layout[i], 3)
        selected = ([x, y, (x + y) % 3, (x - y) % 3][t] == g)
        if b == 0:
            value = "0.09" if selected else "0.07"
        else:
            value = "0.07" if selected else "0.09"
        replacements.append(value)

    rows = []
    for idx, row in enumerate(base):
        new_row = list(row)
        if idx < 9:
            new_row[2] = key
        text = row[4]
        pieces = []
        prev = 0
        for pos, value in zip(positions, replacements):
            pieces.append(text[prev:pos])
            pieces.append(value)
            prev = pos + 4
        pieces.append(text[prev:])
        new_row[4] = "".join(pieces)
        rows.append(new_row)
    cases[key] = rows

with TARGET.open("x", encoding="utf-8") as f:
    json.dump(cases, f, ensure_ascii=False, separators=(",", ":"))

print(f"versions={len(cases)} rows_per_version=81 total_rows={len(cases) * 81} file={TARGET.name}")
