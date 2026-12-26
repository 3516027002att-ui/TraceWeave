"""同一篇论文的表、折线和等高线。只读指定 PDF、软件包和词表。无 R、无抽样。
python -B -X utf8 check_mediation_zero.py paper.pdf package.tar.gz tokenizer.json
"""

from fractions import Fraction as F
from pathlib import Path
from statistics import median
from sys import argv
from unicodedata import normalize
import re

import fitz
from tokenizers import Tokenizer

from check_mediation_lineage import (
    addresses,
    apart,
    blind,
    checked,
    inspect_package,
    rounded,
)


def pair(x):
    return tuple(round(float(t), 9) for t in x)


def cross(a, b):
    """在 .3，.4 两个格点间过零。首点为正，次点为负。"""
    assert a[0] > 0 > b[1]
    return tuple(F(3, 10) + x / (10 * (x - y)) for x, y in zip(a, b, strict=True))


def norm(z, a, b, e):
    """z 在 a,b 内。三位置各有 e 点误差。端点次序固定时比值随中间点增大，随两端减小。"""
    z, a, b, e = map(lambda t: F(str(t)), (z, a, b, e))
    assert min(z - a, b - z) > 2 * e
    return (z - a - 2 * e) / (b - a), (z - a + 2 * e) / (b - a)


def part(s):
    assert s
    assert all(t[0] == "l" for t in s)
    assert all(t[2] == u[1] for t, u in zip(s, s[1:]))
    return [s[0][1]] + [t[2] for t in s]


def source(package):
    r = inspect_package(package)["medsens"]
    checks = {
        1: "medsens <- function(x,",
        517: 'if(class.y=="glm" & class.m=="lm")',
        526: 'type <- "bo"',
        541: "rmvnorm(sims",
        627: "d0[i] <- mean(d0.sim)",
        628: "d1[i] <- mean(d1.sim)",
        642: "lower.d0[i] < 0 & upper.d0[i] > 0",
        643: "lower.d1[i] < 0 & upper.d1[i] > 0",
        665: "rho^2 * (1 - r.sq.m) * (1 - r.sq.y)",
        679: "min(abs(d0 - 0))",
        680: "min(abs(d1 - 0))",
        681: "rho[ii]",
        682: "rho[kk]",
        705: "err.cr.d^2 * (1 - r.sq.m) * (1 - r.sq.y)",
        713: "d0=d0, d1=d1",
        731: 'class(out) <- "medsens"',
        737: "summary.medsens <- function(object",
        742: "print.summary.medsens <- function(x",
        755: "tab.d0[x$ind.d0==1, -5]",
        766: "tab.d1[x$ind.d1==1, -5]",
        778: "round(x$R2tilde.d.thresh[1], 4)",
        785: "round(x$R2tilde.d.thresh[2], 4)",
        878: "plot.medsens <- function(x",
        880: "smooth.effect = FALSE",
        881: "levels = NULL",
        978: 'x$INT || x$type == "bo"',
        999: "eff <- o$eff",
        1011: "lines(r, eff,",
        1035: "R2Mstar <- seq(0, 1 - x$rho.by, 0.01)",
        1036: "R2Ystar <- seq(0, 1 - x$rho.by, 0.01)",
        1043: "R2M <- R2Mtilde; R2Y <- R2Ytilde",
        1045: "length(seq(0, (1 - x$rho.by)^2, 0.0001))",
        1046: "outer(R2Mstar, R2Ystar)",
        1047: "round(sqrt(R2prod.mat), digits=4)",
        1060: 'x$INT || x$type == "bo"',
        1068: "if(!o$show) next",
        1069: "if(is.null(levels))",
        1070: "levels <- pretty(quantile(o$eff, probs=c(0.1,0.9)), 10)",
        1073: "approx(o$eff[((length(o$eff)+1)/2):length(o$eff)], n=dlength)$y",
        1079: "eff[Rprod.mat/0.0001+1]",
        1093: "levels = 0, lwd = lwd + 1",
    }
    for i, literal in checks.items():
        assert literal in r[i], (i, r[i])
    assert [i for i in range(878, 1095) if "levels <-" in r[i]] == [1070]
    # 前一函数整段只按列读x。排除藏在普通参数或转交对象中的另一条通路，限所查文本。
    unusual = [
        i for i in range(1, 734) if re.search(r"\bx\b(?!\$)", r[i].partition("#")[0])
    ]
    assert unusual == [1, 123, 571, 572], unusual
    assert "function(x) tapply(x," in r[123] and all("%x%" in r[i] for i in (571, 572))


def table(body, tk):
    text = body[14]
    rows = re.findall(
        r"\[([12]),\] (0\.[34]) (-?0\.\d{4}) (-?0\.\d{4}) (-?0\.\d{4}) (0\.\d\d) (0\.\d{4})",
        text,
    )
    assert len(rows) == 4
    bounds = []
    impacts = []
    for i, (row, r, e, low, high, s, p) in enumerate(rows):
        assert int(row) == 1 + i % 2 and F(r) ** 2 == F(s) and F(low) < 0 < F(high)
        bounds.append(tuple(t / F(s) for t in rounded(p)))
        impacts.append(rounded(e))
    c = max(t[0] for t in bounds), min(t[1] for t in bounds)
    assert c[0] <= c[1]
    assert text.count("= 0: 0.0493") == 2
    assert body[15].count(".049") == 2 and "product equals .049" in body[15]
    assert "rho.by = 0.1" in text and 'effect.type = "indirect"' in text
    assert 'r.type = "total", sign.prod = "positive"' in body[15]
    for p, s in [
        (14, ["contain zero", "0.0058", "-0.0095", "0.0066", "-0.0118", "0.0493"]),
        (15, [".049", "would be 0", "The bold line"]),
    ]:
        print("PDF整页", p, addresses(body[p], tk, s))
    print("两个量的共同缩放系数", pair(c))
    for j in range(2):
        roots = cross(*impacts[2 * j : 2 * j + 2])
        ideal = tuple(r * r * t for r, t in zip(roots, c, strict=True))
        scaled = tuple(t * F(81, 100) for t in ideal)
        print(
            "表",
            j,
            "分段线性根",
            pair(roots),
            "平方换算",
            pair(ideal),
            "忽略格点误差的程序尺度",
            pair(scaled),
        )
    return impacts, c


def axes(pg, ix):
    """核每侧的轴线、刻度和刻度标签。横轴向右，纵轴取负使其向上。"""
    star = pg.number == 15
    items = pg.get_drawings()
    left = 110 + 210 * ix
    nearby = [
        p["rect"]
        for p in items
        if len(p["items"]) == 1
        and left < p["rect"].x0 < left + 200
        and 135 < p["rect"].y0 < 300
    ]
    xs = sorted({r.x0 for r in nearby if r.width == 0 and 4 < r.height < 5})
    ys = sorted({-r.y0 for r in nearby if r.height == 0 and 4 < r.width < 5})
    words = [
        ((w[0] + w[2]) / 2, -(w[1] + w[3]) / 2, float(w[4].replace("−", "-")))
        for w in pg.get_text("words")
        if left < w[0] + 5 < left + 205 and re.fullmatch(r"−?\d\.\d", w[4])
    ]
    if star:
        assert len(xs) == len(ys) == 11
        xs, ys = xs[::2], ys[::2]
        xr = yr = [j / 5 for j in range(6)]
    else:
        assert len(xs) == 3 and len(ys) == 5
        xr, yr = [-0.5, 0, 0.5], [-0.2, -0.1, 0, 0.1, 0.2]
    for vert, ticks, labels in [(False, xs, xr), (True, ys, yr)]:
        for i, (u, n) in enumerate(zip(ticks, labels, strict=True)):
            assert (
                abs((u - ticks[0]) - (ticks[-1] - ticks[0]) * i / (len(ticks) - 1))
                < 0.012
            )
            assert any(
                v == n
                and (
                    abs(y - u) < 0.025 and x < left + 10
                    if vert
                    else abs(x - u) < 0.025 and -302 < y < -296
                )
                for x, y, v in words
            ), (pg.number, ix, u, n)
    return xs, ys


def rho_plot(pg, j, tab):
    xs, ys = axes(pg, j)
    curves = sorted(
        [s for s in pg.get_drawings() if s["type"] == "s" and len(s["items"]) == 18],
        key=lambda s: s["rect"].x0,
    )
    assert len(curves) == 2
    pts = part(curves[j]["items"])
    vals = []
    for i in (12, 13):
        x, y = pts[i]
        assert abs((x - xs[0]) / (xs[-1] - xs[0]) - 0.5 - (i - 9) / 10) < 0.0001

        def effect(e):
            return tuple(t * F(2, 5) - F(1, 5) for t in norm(-y, ys[0], ys[-1], e))

        value = effect(0)[0]
        vals.append(effect(0.05))
        print(
            "图3",
            j,
            "格点",
            i,
            "纵坐标",
            float(value),
            "容许0.05点",
            pair(vals[-1]),
            "与表的最小间隔",
            float(apart(vals[-1], tab[i - 12])),
        )
    assert [apart(v, t) > 0 for v, t in zip(vals, tab, strict=True)] == [False, True]
    return cross(*vals)


def grid_index(a, b):
    # 令u=a/100，v=b/100。界定 round(sqrt(uv),4)，再允许数值下标截断退一格。
    # 非中点的判别全用整数。结果是向量的零起偏移。
    from math import isqrt

    k = a * b * 10000
    n = isqrt(k)
    assert 4 * k != (2 * n + 1) ** 2
    r = n + int(4 * k > (2 * n + 1) ** 2)
    return max(0, r - 1), r


def product_plot(pg, j, tab, crange, from_plot):
    xs, ys = axes(pg, j)
    zero = sorted(
        [
            s
            for s in pg.get_drawings()
            if s["type"] == "s" and len(s["items"]) > 20 and s["width"] > 0.9
        ],
        key=lambda s: s["rect"].x0,
    )
    assert len(zero) == 2
    pts = part(zero[j]["items"])
    assert len(pts) == 160
    x0, x1 = xs[0], xs[-1]
    y0, y1 = ys[0], ys[-1]

    def prod(pt, e):
        x, y = pt
        return tuple(
            u * v for u, v in zip(norm(x, x0, x1, e), norm(-y, y0, y1, e), strict=True)
        )

    products = [float(prod(pt, 0)[0]) for pt in pts]
    print(
        "图4",
        j,
        "全部粗线顶点中心积最小、中位、最大",
        min(products),
        median(products),
        max(products),
    )
    # 事后选择最接近两轴数值相等的顶点，两个面板同规则。只检验“整条线”这一说法。
    idx = min(
        range(len(pts)),
        key=lambda i: abs((pts[i].x - x0) / (x1 - x0) - (-pts[i].y - y0) / (y1 - y0)),
    )
    print("靠近对角线的顶点", idx, pts[idx])
    for e in (0, 0.05, 0.1, 0.2, 0.3, 0.5):
        p = prod(pts[idx], e)
        print(
            "误差", e, pair(p), "离.049舍入带最小间隔", float(apart(p, rounded(".049")))
        )
        assert (apart(p, rounded(".049")) > 0) == (e <= 0.2)
    # 以下另加边界与线性插值的条件。只用右、上边界给星号坐标定标。
    xend = pts[0].x
    yend = -pts[-1].y
    e = 0.05
    limits = tuple(
        a * b * F(100, 81)
        for a, b in zip(norm(xend, x0, x1, e), norm(yend, y0, y1, e), strict=True)
    )
    assert not apart(limits, crange)
    print("假定零线止于两网格边界时的缩放系数包络", pair(limits))

    def uv(pt):
        return [
            tuple(F(9, 10) * t for t in norm(v, a, b, e))
            for v, a, b in [(pt.x, x0, xend), (-pt.y, y0, yend)]
        ]

    wanted = F(34, 100)
    candidates = [
        (i, u, v)
        for i, pt in enumerate(pts[1:-1], 1)
        for u, v in [uv(pt)]
        if v[0] <= wanted <= v[1] and F(27, 100) < u[0] <= u[1] < F(28, 100)
    ]
    ((i, u, v),) = candidates
    assert v[1] - v[0] < F(1, 100)
    a, b = grid_index(27, 34), grid_index(28, 34)
    assert 2700 < a[0] < a[1] < b[0] < b[1] < 3600
    # .3-.4上效果为线性，沿网格边的等高线插值也为线性。两个端点的目标rho均在同一段。
    root = []
    for h in (0, 1):
        part_u = 100 * u[h] - 27
        root.append(((1 - part_u) * a[h] + part_u * b[h]) / 9000)
    print(
        "网格边顶点",
        i,
        "反推rho区间",
        pair(root),
        "图3",
        pair(from_plot),
        "表",
        pair(cross(*tab)),
    )
    assert apart(root, cross(*tab)) > 0 and not apart(root, from_plot)


def main(pdf, package, token):
    source(package)
    tk = Tokenizer.from_file(str(checked(token, blind.TOKEN)))
    with fitz.open(checked(pdf, blind.PAPER)) as doc:
        body = {
            p: " ".join(normalize("NFKC", doc[p - 1].get_text()).split())
            for p in (14, 15)
        }
        impacts, c = table(body, tk)
        for j in (0, 1):
            tab = impacts[2 * j : 2 * j + 2]
            rr = rho_plot(doc[14], j, tab)
            product_plot(doc[15], j, tab, c, rr)


if __name__ == "__main__":
    if not __debug__ or len(argv) != 4:
        raise SystemExit(__doc__)
    main(*map(Path, argv[1:]))
