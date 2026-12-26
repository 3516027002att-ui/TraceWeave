"""《小取》第 16 段，原件和外层反转，各 87 个原生词号。仅首层第 0 头。
python -B -X utf8 check_xiao_head.py xiao.html [模型目录]
原件同 check_xiao.py，需 bs4、numpy 和 tokenizers。不调用整网。
"""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from tokenizers import Tokenizer

from check_first_head import (
    BLOCK,
    MODEL,
    PREFIX,
    REV,
    WFILE,
    delta,
    direct,
    prepare,
    windows,
)
from check_xiao import adjacent, first, outer, read


def sample(folder, path):
    tok = folder / "tokenizer.json"
    assert (
        sha256(tok.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tk = Tokenizer.from_file(str(tok))
    ps = read(path)
    (rec,) = first(adjacent(ps))
    alt = outer(ps, rec, (1, 0, 0, 1))
    enc = [tk.encode(p[rec[0]], add_special_tokens=False) for p in (ps, alt)]
    ids = np.array([e.ids for e in enc])
    assert ids.shape == (2, 87)
    assert np.flatnonzero(ids[0] != ids[1])[-1] == 65
    assert tk.encode("\n".join(ps), add_special_tokens=False).ids[799:886] == ids[0].tolist()
    digest = sha256(ids.astype("<i4").tobytes()).hexdigest()
    print("两行词号摘要", digest)
    assert digest == "9f6db9f646cad869f19535b17b562675ef30976e2dd585397a3362d9779017bc"
    assert tk.decode(ids[0, 79:].tolist()) == "此一周而一不周者也。"
    for row, ref in zip(ids, ([4, 20, 40, 67], [5, 20, 39, 67]), strict=True):
        assert [
            j for j in range(1, len(row)) if tk.decode(row[j - 1 : j + 1].tolist()) == "待周"
        ] == ref
    return ids, tk


def first_head_slice(folder, ids):
    """读取有限词表需要的首头。各材料在调用处核对自己的尺寸与摘要。"""
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))["text_config"]
    assert cfg["linear_conv_kernel_dim"] == 4 and cfg["layer_types"][0] == "linear_attention"
    assert cfg["linear_num_value_heads"] == cfg["linear_num_key_heads"] == 16
    assert cfg["linear_key_head_dim"] == cfg["linear_value_head_dim"] == 128
    assert cfg["rms_norm_eps"] == 1e-6 and cfg["hidden_act"] == "silu"
    assert (
        json.loads((folder / "openo1-checksums.json").read_text(encoding="utf8"))["revision"] == REV
    )
    tokens = sorted(set(map(int, ids.ravel())))
    h = sha256()
    count = 0
    with (folder / WFILE).open("rb") as f:
        start = 8 + int.from_bytes(f.read(8), "little")
        assert start == 59848
        meta = json.loads(f.read(start - 8))

        def take(name, j, n):
            nonlocal count
            p = meta[PREFIX + name]
            start_byte, end_byte = p["data_offsets"]
            assert p["dtype"] in ("BF16", "F32") and j >= 0 and j + n <= p["shape"][0]
            size = 2 if p["dtype"] == "BF16" else 4
            step = size * int(np.prod(p["shape"][1:]))
            assert p["shape"][0] * step == end_byte - start_byte
            f.seek(start + start_byte + j * step)
            buf = f.read(n * step)
            assert len(buf) == n * step
            h.update(buf)
            count += len(buf)
            a = (
                (np.frombuffer(buf, "<u2").astype("<u4") << 16).view("<f4")
                if size == 2
                else np.frombuffer(buf, "<f4")
            )
            return a.astype(np.float64).reshape(n, *p["shape"][1:])

        def three(kind):
            return np.vstack([take(BLOCK + kind + ".weight", i * 2048, 128) for i in range(3)])

        w = dict(
            E=np.vstack([take("embed_tokens.weight", i, 1) for i in tokens]),
            tokens=np.array(tokens),
            norm=take("layers.0.input_layernorm.weight", 0, 1024),
            weight=three("in_proj_qkv"),
            conv=three("conv1d")[:, 0],
            wa=take(BLOCK + "in_proj_a.weight", 0, 1)[0],
            wb=take(BLOCK + "in_proj_b.weight", 0, 1)[0],
            alog=take(BLOCK + "A_log", 0, 1)[0],
            dt=take(BLOCK + "dt_bias", 0, 1)[0],
        )
    print("嵌入数、权重字节和摘要", len(tokens), count, h.hexdigest())
    return w, (len(tokens), count), h.hexdigest()


def weight_slice(folder, ids):
    w, size, digest = first_head_slice(folder, ids)
    assert size == (25, 846854)
    assert digest == "772427a22da403660e122b7b74e1432dc82934e6a4b1edf7c57d56218bca3b4b"
    return w


def track(steps):
    """稠密列只用作短段参照，初态为零。"""
    n = len(steps)
    m = len(steps[0][-1])
    pre, post, deltas, reads, rows, raw = [], [], [], [], [], []
    s = np.zeros((m, m))
    p = np.zeros((m, n))
    vmat = np.array([step[-1] for step in steps])
    for t, (a, b, q, k, v) in enumerate(steps):
        initial_energy = norm(s) ** 2
        s *= a
        p *= a
        g = k @ p
        u = k @ s
        np.testing.assert_allclose(g @ vmat, u, rtol=3e-12, atol=3e-16)
        d = b * (v - u)
        pre.append(g)
        raw.append(q @ p)
        reads.append(u)
        deltas.append(d)
        p -= b * np.outer(k, g)
        p[:, t] = b * k
        s += np.outer(k, d)
        # 同一次读与写的平方和约束，保持 v、u、v-u 之间的交叉项。
        terminal = norm(s) ** 2 + b * norm(u) ** 2 + b * (1 - b * (k @ k)) * norm(v - u) ** 2
        assert np.isclose(terminal, a * a * initial_energy + b * norm(v) ** 2, rtol=1e-12, atol=1e-16)
        post.append(q @ p)
        np.testing.assert_allclose(post[-1] @ vmat, q @ s, rtol=3e-12, atol=3e-16)
        np.testing.assert_allclose(p @ vmat, s, rtol=3e-12, atol=3e-16)
        rows.append(q @ s)
    return tuple(np.asarray(v) for v in (pre, post, deltas, reads, rows, raw))


def load(folder, path):
    ids, tk = sample(folder, path)
    w = weight_slice(folder, ids)
    local = prepare(w)
    ws = [windows(row) for row in ids]
    cache = {t: local(t) for t in dict.fromkeys(ws[0] + ws[1])}
    seq = [[cache[t] for t in order] for order in ws]
    assert max(j for j, t in enumerate(seq[0]) if seq[1][j] is not t) == 68
    data = [track(row) for row in seq]
    err = max(
        np.max(abs(direct(idrow, w) - observed[4])) for idrow, observed in zip(ids, data, strict=True)
    )
    assert err < 1e-14
    print("逐通道卷积与窗口实现的最大输出误差", err)
    return ids, tk, seq, data


norm = np.linalg.norm


def suffix_check(seq, data):
    """只在共同窗口开始时作一次相减。另核对所有位置展开的状态差。"""

    def entry(steps):
        state = np.zeros((128, 128))
        for a, b, _, k, v in steps[:69]:
            state = a * state
            state += b * np.outer(k, v - k @ state)
        return state

    s = entry(seq[0]) - entry(seq[1])
    bound = norm(s)
    print("第 68 位后入口差", bound)
    dy_ref, _ = delta(seq[0], seq[1])
    print("位置、旧读直接差、传播差、上界、修正差、输出传播差、上界")
    for t, (a, b, q, k, _) in enumerate(seq[0][69:], 69):
        bound *= a
        s *= a
        du = k @ s
        s -= b * np.outer(k, du)
        dy = q @ s
        direct_u = data[0][3][t] - data[1][3][t]
        direct_y = data[0][4][t] - data[1][4][t]
        assert norm(du) <= bound * norm(k) * (1 + 1e-12)
        assert norm(dy) <= bound * norm(q) * (1 + 1e-12)
        assert norm(dy - dy_ref[t]) < 1e-11 * norm(dy)
        assert norm(du - direct_u) < 3e-17 and norm(dy - direct_y) < 3e-18
        if t in (69, 70, 71, 75, 78, 79, 84, 85, 86):
            print(
                t,
                *(
                    f"{x:.7g}"
                    for x in (
                        norm(direct_u),
                        norm(du),
                        bound * norm(k),
                        b * norm(du),
                        norm(dy),
                        bound * norm(q),
                    )
                ),
            )
        if t == 79:
            assert 1.52e-27 < norm(du) < 1.54e-27
        if t == 86:
            assert 8.50e-44 < norm(dy) < 8.54e-44


def rank_check(steps, obs, tokens, tk):
    """排序只给定一段原文，末句与四个地址仅供事后对照。"""
    g, w, d, u, y, h = obs
    vals = np.array([s[-1] for s in steps])
    beta = np.array([s[1] for s in steps])
    qk = np.array([s[2] @ s[3] for s in steps])
    old = np.tril(w, -1)
    np.testing.assert_allclose(old, h - (beta * qk)[:, None] * g, rtol=1e-11, atol=2e-18)
    np.testing.assert_allclose(np.diag(w), beta * qk, rtol=1e-11, atol=2e-18)
    ix = [4, 20, 26, 40, 67]
    assert [i for i, x in enumerate(tokens[:79]) if tk.decode([x]) == "周"] == ix
    print("末句前全部单枚周", ix)
    print("读到此时的旧读数、修正和头输出模长", norm(u[79]), norm(d[79]), norm(y[79]))
    print("位置、写前、无修正查询、实际旧输出")
    for t in (79, 84):
        for i in ix:
            print((t, i), *(f"{x[t, i]:.7g}" for x in (g, h, old)))
    tops = np.argsort(-norm(d, axis=1))[:10]
    assert set(tops) == set(i for i, v in enumerate(tokens) if tk.decode([v]) == "，")
    print("按修正模长前十", tops)
    references = [4, 20, 40, 67]
    for tag, mat in (("旧读", g), ("旧输出", old), ("修正", beta[:, None] * g)):
        best = []
        for t in range(2, len(steps)):
            i, j = np.triu_indices(t, k=1)
            dist = norm(vals[i] - vals[j], axis=1)
            left, right = mat[t, i], mat[t, j]
            swap = abs(left - right) * dist
            weak = np.minimum(abs(left), abs(right)) * dist
            both = np.minimum(swap, weak)
            a, b = swap.argmax(), both.argmax()
            best.append((float(both[b]), t, int(i[b]), int(j[b])))
            if tag == "旧读" and t == 79:
                assert (i[a], j[a]) == (26, 78)
                assert (i[b], j[b]) == (77, 78)
                assert 2.31e-111 < weak[a] < 2.32e-111 and 0.0213 < swap[a] < 0.0214
            if t in (79, 84, 86):
                pick = np.isin(i, references) & np.isin(j, references)
                print(
                    tag,
                    t,
                    "最大交换对、交换差、较弱侧、三项最小值最大对、分数、指定四处中最高",
                    int(i[a]),
                    int(j[a]),
                    f"{swap[a]:.6g}",
                    f"{weak[a]:.6g}",
                    int(i[b]),
                    int(j[b]),
                    f"{both[b]:.6g}",
                    f"{max(both[pick]):.6g}",
                )
            if tag == "旧读":
                x = h[t, i] * g[t, j] - h[t, j] * g[t, i]
                z = old[t, i] * g[t, j] - old[t, j] * g[t, i]
                np.testing.assert_allclose(x, z, rtol=1e-10, atol=2e-22)
        print(tag, "各处最强一对排序，列前五", sorted(best, reverse=True)[:5])
    return beta[:, None] * g


def stream(steps, tau):
    """只保留模长达到 tau 的列。实数式，浮点恰在阈值附近需另加误差界。"""
    live = {}
    saved = {}
    work = 0
    peak = 0
    for t, (a, b, _, k, v) in enumerate(steps):
        selected = []
        fresh = {}
        work += len(live)
        for i, p in live.items():
            p = a * p
            r = b * (k @ p)
            if abs(r) >= tau:
                selected.append((i, r))
            p -= k * r
            if norm(p) >= tau:
                fresh[i] = p
        if b * norm(k) >= tau:
            fresh[t] = b * k
        peak = max(peak, len(fresh))
        for n, (j, right) in enumerate(selected):
            for i, left in selected[:n]:
                factor = min(abs(left), abs(right), abs(left - right))
                if factor < tau:
                    continue
                value = factor * norm(steps[i][-1] - steps[j][-1])
                saved[t, i, j] = value
        live = fresh
    return saved, work, peak


def budget_check(steps, r):
    """开发用的数值阈值只核算法等价性。"""
    d = len(steps[0][3])
    n = len(r)
    tau = 1e-4
    e = r * r
    conv = np.array([s[1] * norm(s[3]) for s in steps]) ** 2
    root = np.sqrt([s[1] for s in steps])
    normalized = r / (root[:, None] * root[None, :])
    assert norm(normalized, 2) <= 1 + 1e-12
    assert norm(r, 2) <= 1 + 1e-12
    assert np.all(e.sum(axis=0) <= conv + 1e-15)
    assert np.all(e.sum(axis=1) <= conv + 1e-15)
    cuts = np.array([e[s:, :s].sum() for s in range(1, n)])
    assert max(cuts) <= d and np.isclose(
        cuts.sum(), (e * (np.arange(n)[:, None] - np.arange(n))).sum()
    )
    print("修正通道最大行、列、跨切口平方和", e.sum(1).max(), e.sum(0).max(), max(cuts))
    sparse, work, peak = stream(steps, tau)
    dense = {}
    for t in range(2, n):
        i, j = np.triu_indices(t, k=1)
        a, b = r[t, i], r[t, j]
        keep = np.minimum(np.minimum(abs(a), abs(b)), abs(a - b))
        for k in np.flatnonzero(keep >= tau):
            dense[t, int(i[k]), int(j[k])] = keep[k] * norm(steps[i[k]][-1] - steps[j[k]][-1])
    assert dense and sparse.keys() == dense.keys()
    assert peak * tau**2 <= d
    for k in dense:
        np.testing.assert_allclose(sparse[k], dense[k], rtol=1e-9, atol=1e-15)
    print(
        "阈值、全体旧位访问数、稀疏访问数、保留列数峰值、过三项门槛的三元组数",
        tau,
        n * (n - 1) // 2,
        work,
        peak,
        len(dense),
    )


def check(path, folder=MODEL):
    ids, tk, seq, data = load(folder, path)
    suffix_check(seq, data)
    response = rank_check(seq[0], data[0], ids[0], tk)
    budget_check(seq[0], response)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit("请启用断言，传入小取页面路径和可选模型目录")
    check(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else MODEL)
