"""按读头前的固定规则核对梁文两处肯否。仅段首零状态的单层单头。
python -B -X utf8 check_liang_head.py 梁文定版.html tokenizer.json
"""

from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from sys import argv
from check_named_effect import token_span, tokens
from check_open_questions import paragraphs
from check_role_transport import frames
from check_first_head import norm
from check_xiao_head import first_head_slice, prepare, windows, np, MODEL, Tokenizer

PRIOR = "87333817ab3f071614c6772c0915929629646e886e641d9ded53d38bd6955601"
TOK = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
IDS = "0879ccbaec8a73127146deb7018cecfb6579c8375b39c6a78d5d514737d406ea"
SLICE = "403e32a89b1d80a72e3d4538a83065c29daa837d4a8584f9600ed00b524b2684"
LAYOUTS = list(product((0, 1), repeat=2))


def layout(ps, tk):
    ((j, a, b),) = frames(ps)
    assert (j, a[:2], b[:2]) == (9, ("敬業", "責任心"), ("樂業", "趣味"))
    topics = (a[0], b[0])
    desc = (a[1], b[1])
    start, end = a[2] - len(a[0]), b[3] + len(b[1])
    versions = {}
    for r, o in LAYOUTS:
        sites = set()
        for mode in ("orig", 0, 1):
            stmt = "，".join(
                topics[i ^ r] + ("不是" if i == mode else "即是") + desc[i ^ o]
                for i in range(2)
            )
            s = ps[j][:start] + stmt + ps[j][end:]
            if (r, o, mode) == (0, 0, "orig"):
                assert s == ps[j]
            ((_, p, q),) = frames(ps[:j] + [s] + ps[j + 1 :])
            pos = [token_span(tk, s, it[2], it[3]) for it in (p, q)]
            assert all(hi == lo + 1 for lo, hi in pos)
            sites.add(tuple(lo for lo, _ in pos))
            # 分句和显式题目匹配。要求每个问法各自配到正确分句和原词。
            for u in range(2):
                clause = next(v for v in (p, q) if v[0] == topics[u])
                expected = "不是" if mode == (u ^ r) else "即是"
                assert (
                    clause[1] == desc[u ^ r ^ o]
                    and s[clause[2] : clause[3]] == expected
                )
                ids = tokens(tk, s + "再問" + topics[u])
                assert len(ids) == 77 and tk.decode([ids[-1]]) == "業"
                versions[r, o, mode, u] = ids
        assert sites == {(47, 53 - o)}
    ids = np.asarray(list(versions.values()), dtype="<i4")
    assert ids.shape == (24, 77)
    for r, o in LAYOUTS:
        for mode in ("orig", 0, 1):

            def changed(a, b):
                return np.flatnonzero(np.asarray(a) != b).tolist()

            assert changed(versions[r, o, mode, 0], versions[r, o, mode, 1]) == [75]
            for u in range(2):
                if mode != "orig":
                    assert changed(
                        versions[r, o, mode, u], versions[r, o, "orig", u]
                    ) == [(47, 53 - o)[mode]]
    assert sha256(ids.tobytes()).hexdigest() == IDS
    print("词号矩阵", IDS, "分句与题目匹配通过")
    return versions


def update(s, p):
    alpha, beta, _, k, v = p
    return alpha * s + beta * np.outer(k, v - alpha * (k @ s))


def change_only_value(base, alt, j):
    _, beta, _, k, v = base[j]
    return beta * np.outer(k, alt[j][4] - v)


def prefix(base, variants, sites):
    state = np.zeros((128, 128))
    before = {}
    for j, p in enumerate(base[:75]):
        if j in sites or j in {i + 4 for i in sites}:
            before[j] = state.copy()
        state = update(state, p)
    out = []
    for i, j in enumerate(sites):
        alt = variants[i]
        assert [u for u in range(75) if base[u] is not alt[u]] == list(range(j, j + 4))
        # 仅重算变动的四步。直接对点积展开差，保留门、擦除、写入三者的改变。
        dx = np.zeros_like(state)
        ref = before[j].copy()
        for h in range(j, j + 4):
            a, b, _, k, v = alt[h]
            aa, bb, _, kk, vv = base[h]
            dx = a * (dx - b * np.outer(k, k @ dx)) + (a - aa) * ref
            dx += b * np.outer(k, v - a * (k @ ref)) - bb * np.outer(
                kk, vv - aa * (kk @ ref)
            )
            ref = update(ref, base[h])
        assert np.array_equal(ref, before[j + 4])
        # 独立起算两份原文至窗口末端，不相减两个已经下溢的终态。
        updated = before[j].copy()
        for step in alt[j : j + 4]:
            updated = update(updated, step)
        assert norm(updated - ref - dx) < 1e-10 * norm(dx)
        out.append(((dx, j + 4), (change_only_value(base, alt, j), j + 1)))
    return out, state


def propagate(x, seq):
    y = x.copy()
    for a, b, _, k, _ in seq:
        y = a * (y - b * np.outer(k, k @ y))
    return y


def response(base, channels):
    q = base[-1][2]
    result = np.empty((2, 2))
    check = np.empty_like(result)
    err = []
    for i, items in enumerate(channels):
        for mode, (x, j) in enumerate(items):
            # 先传播状态的变化，再用该题目下的查询读取。
            propagated = q @ propagate(x, base[j:])
            # 从固定读点往前走。单独累积衰减对数。
            u = q.copy()
            loga = 0.0
            for a, b, _, k, _ in reversed(base[j:]):
                u -= b * (u @ k) * k
                loga += np.log(a)
            z = u @ x
            assert norm(z) > 0 and norm(propagated) > 0
            check[mode, i] = np.log10(norm(propagated))
            result[mode, i] = (loga + np.log(norm(z))) / np.log(10)
            err.append(norm(propagated - np.exp(loga) * z) / norm(propagated))
    return result, check, max(err)


def cross(m):
    return m[0, 0] + m[1, 1] - m[0, 1] - m[1, 0]


def run(path, token):
    assert (
        sha256(
            Path(__file__).with_name("梁文两处肯否-读头前.md").read_bytes()
        ).hexdigest()
        == PRIOR
    )
    assert sha256(token.read_bytes()).hexdigest() == TOK
    ps = paragraphs(path, "2027137")
    rows = layout(ps, Tokenizer.from_file(str(token)))
    w, size, digest = first_head_slice(MODEL, np.asarray(list(rows.values())))
    assert size == (58, 914438) and digest == SLICE
    step = cache(prepare(w))
    states = {k: [step(t) for t in windows(np.array(ids))] for k, ids in rows.items()}
    outcomes = [[], []]
    raw = [0, 0]
    direct_lost = 0
    errors = []
    for r, o in LAYOUTS:
        left = states[r, o, "orig", 0]
        variants = [states[r, o, i, 0] for i in range(2)]
        sites = (47, 53 - o)
        changes, origin = prefix(left, variants, sites)
        lines = []
        for u in range(2):
            base = states[r, o, "orig", u]
            for mode in ("orig", 0, 1):
                assert all(
                    a is b
                    for a, b in zip(
                        states[r, o, mode, 0][:75],
                        states[r, o, mode, u][:75],
                        strict=True,
                    )
                )
                assert all(
                    a is b
                    for a, b in zip(states[r, o, mode, u][75:], base[75:], strict=True)
                )
            val, other, err = response(base, changes)
            errors.append(err)
            assert err < 1e-10
            lines.append((val, other))
            # 另外把两版分别运行到终点，观察直接相减会丢掉什么。
            A = update(update(origin, base[75]), base[76])
            for i, j in enumerate(sites):
                alt = states[r, o, i, u]
                x = np.zeros_like(origin)
                for s in alt:
                    x = update(x, s)
                direct_lost += int(np.array_equal(base[-1][2] @ A, alt[-1][2] @ x))
        for mode in range(2):
            m, n = [np.stack([line[k][mode] for line in lines]) for k in range(2)]
            D = cross(m) * (-1) ** r
            assert abs(D - cross(n) * (-1) ** r) < 1e-10 and np.sign(D) == np.sign(
                cross(n) * (-1) ** r
            )
            outcomes[mode].append(D)
            choices = np.argmax(m, axis=1)
            raw[mode] += sum(int(i == (u ^ r)) for u, i in enumerate(choices))
            print(
                "布局",
                (r, o),
                "改词" if not mode else "单值",
                "log10强度",
                m.round(7).tolist(),
                "对齐差",
                round(D, 9),
                "各问首选",
                choices.tolist(),
            )
    print(
        "完整词与单值的正向版数",
        [sum(t > 0 for t in line) for line in outcomes],
        "逐问首选正确",
        raw,
    )
    print(
        "直接相减为零的格数",
        direct_lost,
        "最大相对差",
        max(errors),
        "局部四元组数",
        step.cache_info().currsize,
    )
    return rows, outcomes, raw, size, digest


if __name__ == "__main__":
    if not __debug__ or len(argv) != 3:
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
