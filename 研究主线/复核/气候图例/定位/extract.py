import json
import time
from collections import Counter

START = time.perf_counter()

with open("fig.json", "r", encoding="utf-8") as f:
    data = json.load(f)

words = data["words"]
paths = data["paths"]


def rect_center(rect):
    return ((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0)


def center_in(rect, cx, cy):
    return rect[0] <= cx <= rect[2] and rect[1] <= cy <= rect[3]


def is_big_hex(p):
    pid, rect, dtype, fill, stroke, shape = p
    w = rect[2] - rect[0]
    h = rect[3] - rect[1]
    return (
        shape == "llllll"
        and stroke is not None
        and 18.0 <= w <= 21.0
        and 22.0 <= h <= 24.0
    )


# All six-line outline shapes (same regular-hexagon shape family, including
# the smaller legend swatches that have no embedded abbreviation).
hex_like = [p for p in paths if p[5] == "llllll" and p[4] is not None]
big_hexes = [p for p in hex_like if is_big_hex(p)]

# Pair words by abbreviation-rectangle center falling inside a hexagon bbox.
cells_raw = []
other = []
for hexp in hex_like:
    hid = hexp[0]
    hrect = hexp[1]
    inside_words = []
    for w in words:
        wx, wy = rect_center(w[2])
        if center_in(hrect, wx, wy):
            inside_words.append(w)
    if hexp in big_hexes and len(inside_words) == 1:
        w = inside_words[0]
        cells_raw.append(
            {
                "hex": hexp,
                "word": w,
                "dots": [],
            }
        )
    else:
        other.append(hid)

# Panel grouping by the two largest gaps between distinct rounded center-y rows.
ys = sorted(set(round(rect_center(h[1])[1], 1) for h in big_hexes))
gaps = []
for i in range(len(ys) - 1):
    gaps.append((round(ys[i + 1] - ys[i], 10), ys[i], ys[i + 1]))
top2 = sorted(gaps, key=lambda g: (-g[0], g[1]))[:2]
cuts = sorted((g[1], g[2]) for g in top2)


def panel_for_y(y):
    ry = round(y, 1)
    if ry < cuts[0][1]:
        return "a"
    if ry < cuts[1][1]:
        return "b"
    return "c"


# Curve-only dot candidates with diameter in [1, 4].
dot_paths = []
for p in paths:
    shape = p[5]
    rect = p[1]
    w = rect[2] - rect[0]
    h = rect[3] - rect[1]
    if shape and set(shape) == {"c"} and 1.0 <= w <= 4.0 and 1.0 <= h <= 4.0:
        dot_paths.append(p)

# Assign dots by center inside each named cell's outer frame.
cells = []
for item in cells_raw:
    hexp = item["hex"]
    w = item["word"]
    hrect = hexp[1]
    dot_ids = []
    for dp in dot_paths:
        cx, cy = rect_center(dp[1])
        if center_in(hrect, cx, cy):
            dot_ids.append(dp[0])
    dot_ids.sort()
    item["dots"] = dot_ids
    panel = panel_for_y(rect_center(hrect)[1])
    fill = hexp[3]
    if fill is not None:
        fill = list(fill)
    cells.append([panel, w[1], w[0], hexp[0], dot_ids, fill])

cells.sort(key=lambda row: (row[0], row[1], row[3]))

# Dots shared by more than one named cell.
usage = Counter()
for row in cells:
    for did in row[4]:
        usage[did] += 1
multiple = sorted(did for did, n in usage.items() if n > 1)
other.sort()

out = {"cells": cells, "other": other, "multiple": multiple}

# One cell per line.
lines = ['{"cells":[']
for i, row in enumerate(cells):
    comma = "," if i < len(cells) - 1 else ""
    lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + comma)
lines.append('],"other":' + json.dumps(other, separators=(",", ":")) + ',"multiple":' + json.dumps(multiple, separators=(",", ":")) + "}")
content = "\n".join(lines) + "\n"

with open("cells.json", "x", encoding="utf-8") as f:
    f.write(content)

elapsed = time.perf_counter() - START
panel_counts = Counter(row[0] for row in cells)
print("cells", len(cells))
print("panels", {k: panel_counts.get(k, 0) for k in ("a", "b", "c")})
print("other", len(other), other)
print("multiple", len(multiple), multiple)
print("big_hexes", len(big_hexes), "hex_like", len(hex_like), "dot_candidates", len(dot_paths))
print("gaps_top", sorted(gaps, key=lambda g: (-g[0], g[1]))[:5])
print("cuts", cuts)
print("elapsed_sec", round(elapsed, 4))
