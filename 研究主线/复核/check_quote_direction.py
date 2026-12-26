"""梁文定版和三个引号外排版。七枚原词、首层第 0 头，双精度参考，未跑整网。
python -B -X utf8 check_quote_direction.py 梁文.html [模型文件夹]
复用 check_quote_head、check_exposing_relation 的权重、分词和改写约定。
"""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from sys import argv

from check_xiao_head import MODEL, first_head_slice, prepare, np, windows
from check_quote_head import box, norm
from check_first_head import WFILE, PREFIX, BLOCK
from check_exposing_relation import variants, layouts, solve


def locate(tk, raw, pad):
    rows = raw + pad + variants(tk, raw)
    style = list(range(4)) * 4
    # 原排长度不同。只用同长的 12 版提议，原排留作地址核对。
    (bit,) = solve(rows[4:], style[4:], 0)
    assert bit == (0, 1, 0, 1) * 3
    bit = bit[:4] * 4
    ws = [windows(t)[3:] for t in rows]
    joint = set.intersection(
        *[{k for k, v in Counter(s).items() if v == 1} for s in ws]
    )
    changed, selected = [], {}
    for k in sorted(joint):
        at = [s.index(k) for s in ws]
        z = [t[j - 1] if j else -1 for t, j in zip(rows, at, strict=True)]
        if len(set(z)) > 1:
            changed.append(tk.decode(k))
            if len(set(z)) == len(set(zip(z, bit, strict=True))) == 2:
                selected[k] = at
    print(
        "共同四词窗、左邻变动、可分组",
        len(joint),
        changed,
        [tk.decode(k) for k in selected],
    )
    assert (len(joint), len(changed), len(selected)) == (79, 6, 2)
    texts = []
    for k, at in sorted(selected.items(), key=lambda p: tk.decode(p[0])):
        assert min(at) >= 3
        texts.extend(
            sorted(set(t[j - 3 : j + 4] for t, j in zip(rows, at, strict=True)))
        )
    texts.sort(key=lambda t: (-t[-1], -t[1]))
    assert [tk.decode(q) for q in texts] == [
        "「" + left + "終日，" + right
        for right in ["無", "言"]
        for left in ["飽食", "群居"]
    ]
    return np.array([i for q in rows for i in q]), texts


def gate_proj(folder):
    dig = sha256()
    with (folder / WFILE).open("rb") as fp:
        n = int.from_bytes(fp.read(8), "little")
        mm = json.loads(fp.read(n))

        def part(name, shape, nrow, ncol):
            info = mm[PREFIX + BLOCK + name + ".weight"]
            offset, end = info["data_offsets"]
            assert info["shape"] == shape and info["dtype"] in ("BF16", "F32")
            sz = 4 if info["dtype"] == "F32" else 2
            stride = sz * shape[-1]
            assert sz * int(np.prod(shape)) == end - offset
            pieces = []
            for i in range(nrow):
                fp.seek(8 + n + offset + i * stride)
                raw = fp.read(sz * ncol)
                assert len(raw) == sz * ncol
                dig.update(raw)
                pieces.append(raw)
            b = b"".join(pieces)
            u = (
                np.frombuffer(b, "<f4")
                if sz == 4
                else (np.frombuffer(b, "<u2").astype("<u4") << 16).view("<f4")
            )
            return u.astype(np.float64).reshape(nrow, ncol)

        scale = part("norm", [128], 1, 128)[0]
        zw = part("in_proj_z", [2048, 1024], 128, 1024)
        o = part("out_proj", [1024, 2048], 1024, 128)
    print("门和投影额外 524800 字节", dig.hexdigest())
    assert (
        dig.hexdigest()
        == "5cf24d9e0c3eed09f6701f37e82c549cc22e673b94ab603c1b19ce4595df4532"
    )
    return scale, zw, o


def inputs(folder, flat, tks):
    W, size, digest = first_head_slice(folder, flat)
    assert size == (71, 941062)
    assert digest == "2f0f34593ffee9a39a29a027a8f0da914a98e25c3f99f8aebff153d32369ea05"
    loc = prepare(W)
    e = W["E"]
    x = e / np.sqrt((e * e).mean(1, keepdims=True) + 1e-6) * (1 + W["norm"])
    am = max(np.exp(-np.exp(W["alog"]) * np.logaddexp(0, x @ W["wa"] + W["dt"])))
    bm = max(1 / (1 + np.exp(-(x @ W["wb"]))))
    pv = x @ W["weight"][256:].T
    conv = W["conv"][256:]
    v = norm(abs(pv).max(0) * abs(conv).sum(1))
    bound = v * np.sqrt(bm / (1 - am**2))
    print("衰减门与写门上界、值上界、任意长度入口界", am, bm, v, bound)
    assert 4.049 < bound < 4.05
    refined = []
    for y in tks:
        bb = bound
        for j in range(3):
            # 门只看当前词。已知的三枚词逐次替换最坏界。未知处也允许左侧补零。
            a, b = loc((-1, -1, -1, y[j]))[:2]
            u = (pv[np.searchsorted(W["tokens"], y[: j + 1])] * conv[:, 3 - j :].T).sum(
                0
            )
            vmax = norm(u) + sum(norm(pv * f, axis=1).max() for f in conv[:, : 3 - j].T)
            bb = np.sqrt((a * bb) ** 2 + b * vmax**2)
        refined.append(bb)
    print("带前三枚原词的入口界", refined)
    assert max(refined) < 1.252
    wins = [windows(t)[-4:] for t in tks]
    cache = {k: loc(k) for k in set(k for y in wins for k in y)}
    assert len(cache) == 8
    seq = [[cache[k] for k in y] for y in wins]
    scale, zw, o = gate_proj(folder)
    idx = np.searchsorted(W["tokens"], [t[-1] for t in tks])
    z = x[idx] @ zw.T
    gain = scale * z / (1 + np.exp(-z))
    assert np.array_equal(gain[0::2], gain[1::2])
    return seq, bound, np.array(refined), gain, o


def cos(p, q):
    return p @ q / norm(p) / norm(q)


def pair(c):
    return c[0] - c[1], c[3] - c[2]


def state(st):
    u = np.zeros((128, 128))
    for alpha, beta, q, k, v in st:
        u = alpha * (u - beta * np.outer(k, k @ u)) + beta * np.outer(k, v)
    return u


def eff(step):
    alpha, beta, q, k, v = step
    return alpha * (q - beta * (q @ k) * k)


def project(c, gain, o):
    return ((c / np.sqrt((c * c).mean(1, keepdims=True) + 1e-6)) * gain) @ o.T


def bf16(v):
    # 先转成 float32，再圆整到 BF16，偶数优先。这里只作单处扰动。
    z = v.astype("<f4").view("<u4")
    return ((z + 0x7FFF + ((z >> 16) & 1)) & 0xFFFF0000).view("<f4").astype(np.float64)


def readouts(seq, bound, gain, o):
    g, h = map(eff, [seq[0][-1], seq[2][-1]])
    for n in (1, 2, 3, 4):
        c, r = map(np.array, zip(*(box(s[-n:], bound) for s in seq), strict=True))
        p, q = pair(c)
        ds = state(seq[0][-n:-1]) - state(seq[1][-n:-1])
        assert norm(p - g @ ds) < 1e-18 and norm(q + h @ ds) < 1e-18
        if n == 1:
            assert norm(p) == norm(q) == 0
            continue
        after = project(c, gain, o)
        print(
            "步数、两差模长、前后余弦",
            n,
            norm(p),
            norm(q),
            cos(p, q),
            cos(*pair(after)),
        )
        assert cos(p, q) > 0 and cos(*pair(after)) > 0
    print("同左端差的两个读向量余弦、四个半径", cos(g, h), r)
    assert 0.744 < cos(g, h) < 0.745 and 0.832 < cos(p, q) < 0.834
    rho, sigma = r[:2].sum(), r[2:].sum()
    phi = np.arccos(cos(p, q))
    a, b = np.arcsin(rho / norm(p)), np.arcsin(sigma / norm(q))
    assert phi + a + b < np.pi / 2
    lower = np.cos(phi + a + b)
    print(
        "双侧可变时余弦下界、双向投影半差下界",
        lower,
        (norm(q) * np.cos(phi + a) - sigma) / 2,
        (norm(p) * np.cos(phi + b) - rho) / 2,
    )
    assert 0.750 < lower < 0.751
    for i, j in ((0, 1), (3, 2)):
        direction = (c[i] - c[j]) / norm(c[i] - c[j])
        y = c @ direction
        answer = y > (y[i] + y[j]) / 2
        print("起点、按该对中心阈值读四处", i, answer)
        assert answer[3 - i] == answer[3 - j]
    normed = c / np.sqrt((c * c).mean(1, keepdims=True) + 1e-6)
    print("只归一化、再施门、额外只舍入头内输出、只舍入门后、只舍入投影项")
    print(
        *(
            cos(*pair(t))
            for t in (
                normed,
                normed * gain,
                project(bf16(c), gain, o),
                bf16(normed * gain) @ o.T,
                bf16(after),
            )
        )
    )
    return c, r


def every_label(c, r):
    # 输入中心行，构造所有标签的共同可行余量，再用最差标签给出反向界。
    z = c[1:] - c[0]
    s = np.linalg.svd(z, compute_uv=False)
    assert min(s) > 1.5e-8
    mat = np.linalg.pinv(z) @ (np.eye(4)[1:] - np.eye(4)[0])
    signs = np.array([(1,) + v for v in product((1, -1), repeat=3)])

    def norms(t):
        return norm((signs * (r + t)) @ mat.T, axis=1)

    lo, hi = 0.0, 1e-7
    assert max(norms(lo)) < 1 < max(norms(hi))
    for _ in range(60):
        mid = (lo + hi) / 2
        if max(norms(mid)) < 1:
            lo = mid
        else:
            hi = mid
    j = norms(lo).argmax()
    for v in signs:
        w = mat @ ((r + lo) * v)
        bias = v[0] * (r[0] + lo) - c[0] @ w
        assert norm(w) <= 1 + 1e-11 and np.min((c @ w + bias) * v - r) >= lo - 1e-17
    w = mat @ ((r + lo) * signs[j])
    dual = mat.T @ w
    dual[0] = -sum(dual[1:])
    assert np.array_equal(np.sign(dual), signs[j])
    upper = (norm(z.T @ dual[1:]) - abs(dual) @ r) / np.sum(abs(dual))
    print(
        "奇异值、零余量最大范数、最紧符号、下界、上界",
        s,
        max(norms(0)),
        signs[j],
        lo,
        upper,
    )
    assert (
        list(signs[j]) == [1, -1, 1, -1]
        and 5.428e-9 < lo < 5.430e-9
        and abs(upper - lo) < 1e-17
    )


def projected_bound(c, r, gain, o):
    p, q = pair(project(c, gain, o))
    M, N = [o * gain[j] for j in (0, 2)]
    ep, eq = 1000 * (r[0::2] + r[1::2])
    den = norm(p) * norm(q)
    vals = (
        np.array(
            [p @ q, ep * norm(M.T @ q), eq * norm(N.T @ p), ep * eq * norm(M.T @ N, 2)]
        )
        / den
    )
    lp, lq = ep * norm(M, 2) / norm(p), eq * norm(N, 2) / norm(q)
    lb = vals[0] - sum(vals[1:])
    print("输出项的中心余弦、误差三项、相对内积下界", vals, lb)
    if lb > 0:
        print("输出项余弦下界", lb / ((1 + lp) * (1 + lq)))
    return lb


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    folder = Path(argv[2]) if len(argv) == 3 else MODEL
    flat, tks = locate(*layouts(Path(argv[1]), folder / "tokenizer.json"))
    seq, bound, refined, gain, o = inputs(folder, flat, tks)
    c, r = readouts(seq, bound, gain, o)
    every_label(c, r)
    assert projected_bound(c, r, gain, o) < 0
    assert projected_bound(c, r * refined / bound, gain, o) > 0.069
    print("OK")
