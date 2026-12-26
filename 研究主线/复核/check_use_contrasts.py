"""九项差及三种来源的离线复核。无参数只核公式。可选 --rmd FILE [--tokenizer FILE]。
仅核指定版本三条减式和两种诊断对照，不执行 R、模型或网络请求。
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

from check_hu import checked
from check_reuse_width import get_alternatives


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def sq(a):
    return sum(x*x for x in a)


def edge(x):
    a, b, c = x
    return a-b, b-c, c-a


def center(y):
    # 求零和三元组 x，使得 edge(x) == y
    assert sum(y) == 0
    x = tuple(F(a-b, 3) for a, b in zip(y, y[-1:]+y[:-1], strict=True))
    assert sum(x) == 0 and edge(x) == y and sq(y) == 3 * sq(x)
    return x


def energy(*signals):
    # 每项给出在 GN、NB、BG 三条有向边上的响应。
    w = (F(3, 2), F(1), F(1, 2))[:len(signals)]
    z = [center(x) for x in signals]
    mid = tuple(sum(a*b for a, b in zip(w, col, strict=True))/sum(w)
                for col in zip(*z, strict=True))
    value = sum(k*sq(sub(x, mid)) for k, x in zip(w, z, strict=True))
    both = sum(w[i]*w[j]*sq(sub(signals[i], signals[j])) for i, j
               in combinations(range(len(signals)), 2))/(3*sum(w))
    assert value == both
    # 显式还原每一整块。两行原量取 ±z/2，均可同时加同一常量。
    delta = [sub(t, mid) for t in z]
    p = tuple(x/2 for x in edge(delta[0]))
    direct = sq(p)+sq(p)+sq(delta[1])
    if len(delta) == 3:
        raw = tuple(x/2 for x in delta[2])
        direct += sq(raw)+sq(raw)
    assert direct == value
    return value


ZERO = (0, 0, 0)
BOTH = (1, -1, 0)
LAST = (F(-1, 2), F(-1, 2), 1)
TRI = ((1, 0, -1), (-1, 1, 0), (0, -1, 1))
# R^2 取 (1,0)、(−1/2,√3/2)、(−1/2,−√3/2)。第二坐标以下只存 √3 的系数。
X = (1, F(-1, 2), F(-1, 2))
Y = (0, F(1, 2), F(-1, 2))


def shifted(t, i):
    return t[i:]+t[:i]


def formula():
    assert energy(BOTH, ZERO) == F(2, 5)
    assert energy(LAST, ZERO) == F(3, 10)
    assert energy((1, 1, -2), ZERO) == F(6, 5)
    assert all(max(abs(x), abs(y)) == 1 for x, y in zip(BOTH, LAST, strict=True))
    assert energy(BOTH, ZERO) + energy(LAST, ZERO) == F(7, 10)
    assert energy(X, ZERO) + 3*energy(Y, ZERO) == F(3, 5)
    assert all(x*x+3*y*y == 1 for x, y in zip(X, Y, strict=True))
    print("两种来源。核两项、单次核三项、分次逐项、两次联合",
          "2/5, 6/5, 7/10, 3/5")
    assert energy(*TRI) == F(11, 6)
    xs, ys = [[shifted(s, i) for i in range(3)] for s in (X, Y)]
    # 两个坐标整体再除以 √3。两两距离平方都是 1。
    for i, j in combinations(range(3), 2):
        assert sorted(map(abs, sub(TRI[i], TRI[j]))) == [1, 1, 2]
        dx, dy = sub(xs[i], xs[j]), sub(ys[i], ys[j])
        assert all(x*x+3*y*y == 3 for x, y in zip(dx, dy, strict=True))
    assert (energy(*xs)+3*energy(*ys))/3 == F(11, 12)
    print("再含重算。单次与两次联合", "11/6, 11/12")
    # 两来源的边信号同取一份供体，整组的共同测试。
    for p in [BOTH, (1, 1, -2)]:
        readings = {}
        for choice in product((0, 1), repeat=3):
            score = tuple(t if bit == 0 else 0 for t, bit in zip(p, choice, strict=True))
            k = sum(choice)
            width = 3-k+int(k > 0)
            readings.setdefault(score, set()).add(width)
        if p == BOTH:
            assert len(readings) == 4 and readings[p] == {3} and readings[ZERO] == {1, 2}
        else:
            assert len(readings) == 8
    # 共同改变两块，原量不变。P 与 V 同答但都不同于重算。
    t = (1, 1, -2)
    assert energy(t, t) == 0 and energy(t, t, ZERO) == F(5, 6)
    print("同换两块，忽略原量自洽，带上原量后的平方偏离为 5/6")


def manuscript(path, tok):
    pairs = get_alternatives(path)
    assert list(pairs) == ["diff_diff_"+v+"_SO" for v in ("GN", "GB", "BN")]
    if not tok:
        return
    from tokenizers import Tokenizer
    enc = Tokenizer.from_file(str(checked(tok, 2)))
    lines = [""] + path.read_text(encoding="utf8").splitlines()
    found = []
    for n, (old, other) in enumerate(pairs.values(), 1528):
        line = lines[n]
        assert all(line.count(x) == 1 for x in old)
        alt = line.replace(old[0], other[0]).replace(old[1], other[1])
        a, b = [enc.encode(s, add_special_tokens=False) for s in (line, alt)]
        j = next(i for i, (x, y) in enumerate(zip(a.ids, b.ids)) if x != y)
        assert line[:a.offsets[j][0]] == alt[:b.offsets[j][0]]
        found.append((n, len(a.ids), len(b.ids), j, a.tokens[j], b.tokens[j]))
    assert found == [(1528, 21, 19, 8, "_G", "_SO"), (1529, 18, 18, 7, "_GB", "_SO"),
                     (1530, 20, 18, 8, "_B", "_SO")]
    print("逐行原生词号。行、原长、改长、首次区别、原词、替代词", found)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rmd", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if not __debug__ or args.tokenizer and not args.rmd:
        parser.error("请打开断言，使用分词器时还须给出同版 Rmd")
    formula()
    if args.rmd:
        manuscript(args.rmd, args.tokenizer)
