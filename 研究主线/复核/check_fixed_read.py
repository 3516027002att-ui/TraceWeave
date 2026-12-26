"""复算封存 JSS 窗口，保留衰减的对数。只读第一层第零头，不进行整网推断。
python -B -X utf8 check_fixed_read.py 论文.pdf tokenizer.json
"""

from math import log, log10
from pathlib import Path
from sys import argv
from check_mediation_lineage import replay
from check_xiao_head import first_head_slice, MODEL, prepare, windows, direct, np

LOCK = "728758b14748d3c65ccf3bc3f3c6b5cb51f811561f2f50da98f09540c3e88544"


def tags(spans):
    lo, hi = spans[-1]
    groups = np.full(hi, len(spans) - 1, dtype=int)
    for h, (a, b) in enumerate(spans[:-1]):
        groups[a : min(lo - 3, b)] = h
    assert all(np.count_nonzero(groups == s) > 0 for s in range(len(spans)))
    return groups


def backward(seq, lo, g, keep_decay=True):
    """对每个读点逆扫。把每个段内最晚写入处的衰减作为公因子，保留向量抵消。"""
    n, dim = len(seq), len(seq[0][2])
    arrays = np.zeros((int(max(g)) + 1, n - lo, dim))
    logs = np.full(arrays.shape[:2], -np.inf)
    raw = np.zeros_like(arrays)
    errdir = 0
    for t in range(lo, n):
        u = seq[t][2].copy()
        old = u.copy()
        a = 0.0
        for j in range(t, -1, -1):
            alpha, beta, _, k, v = seq[j]
            r = g[j]
            if logs[r, t - lo] == -np.inf:
                logs[r, t - lo] = a
            gain = beta * (u @ k)
            arrays[r, t - lo] += np.exp(a - logs[r, t - lo]) * gain * v
            u -= gain * k
            if keep_decay:
                a += log(alpha)
            # 按封存方式走一次普通逆扫
            val = beta * (old @ k)
            raw[r, t - lo] += val * v
            old = (alpha if keep_decay else 1.0) * (old - val * k)
        errdir = max(errdir, abs(np.linalg.norm(u)))
    assert np.isfinite(logs).all() and errdir <= 1 / np.sqrt(dim)
    return arrays, logs, raw


def forward(seq, lo, g, group, keep_decay=True):
    """只在一组的写入处注入 v，其他地方继续做原有的擦除。按二进制重标度。
    独立于反扫的累计对数和段内缩放。在未写完整段之前也按需缩放。
    """
    m = len(seq[0][2])
    state = np.zeros((m, m))
    vectors = []
    logs = []
    exponent = 0
    for i, (alpha, beta, q, k, v) in enumerate(seq):
        if keep_decay:
            state *= alpha
        d = -(k @ state)
        if g[i] == group:
            d += np.ldexp(v, -exponent)
        state += np.outer(k, beta * d)
        peak = np.max(abs(state))
        if peak:
            _, power = np.frexp(peak)
            state = np.ldexp(state, -int(power))
            exponent += int(power)
        if i >= lo:
            vectors.append(q @ state)
            logs.append(exponent * log(2))
    return np.asarray(vectors), np.asarray(logs)


def log_energy(v, a):
    scale = a.max(axis=1)
    z = v * np.exp(a - scale[:, None])[:, :, None]
    return (2 * scale + np.log((z * z).sum(axis=(1, 2)))) / log(10)


def run(seq, spans, true_out=None, keep=True):
    g = tags(spans)
    lo, hi = spans[-1]
    assert hi == len(seq)
    v, a, raw = backward(seq, lo, g, keep)
    m = v.shape[0] - 1
    log_e = log_energy(v, a)
    counts = np.bincount(g)
    raw_e = np.square(raw).sum(axis=(1, 2))
    if keep:
        assert true_out is not None
        assert np.max(abs(raw.sum(axis=0) - true_out[lo:hi])) < 1e-13
        assert (
            np.max(abs((v * np.exp(a)[:, :, None]).sum(axis=0) - true_out[lo:hi]))
            < 1e-13
        )
    error = 0.0
    for r in range(m):
        vf, af = forward(seq, lo, g, r, keep)
        ref = v[r] * np.exp(a[r] - af)[:, None]
        ev = np.linalg.norm(ref - vf, axis=1) / np.linalg.norm(vf, axis=1)
        error = max(error, max(ev))
        assert np.all(np.isfinite(ev))
        check = log_energy(vf[None], af[None])[0]
        assert abs(log_e[r] - check) < 1e-9
        if raw_e[r] > 1e-300:
            assert abs(log10(raw_e[r]) - log_e[r]) < 1e-9
    print("保留衰减" if keep else "删去衰减的诊断", "前后两算最大相对误差", error)
    assert error < 1e-9
    return log_e[:m], counts[:m], raw_e[:m], v[:m], a[:m]


def report(pdf, token):
    d = replay(pdf, token)
    ids = np.asarray(d["ids"])
    spans = d["spans"]
    w, size, digest = first_head_slice(MODEL, ids)
    assert size == (125, 1051654) and digest == LOCK
    st = prepare(w)
    seq = [st(row) for row in windows(ids)]
    assert all(0 < alpha <= 1 and 0 < beta < 1 for alpha, beta, _, _, _ in seq)
    out = direct(ids, w)
    le, n, re, v, a = run(seq, spans, out)
    dx, dc, _, _, _ = run(seq, spans, keep=False)
    assert np.array_equal(n, dc)
    assert list(re == 0) == [True] * 3 + [False] * 3
    assert np.isfinite(le).all()
    # 单纯用各位置的 alpha 乘积，为每次写入分配单位平方能量。不看 q,k,v。
    g = tags(spans)
    lo, hi = spans[-1]
    prefix = np.cumsum([log(rec[0]) for rec in seq])

    def only_gate(r):
        terms = 2 * (prefix[None, lo:hi] - prefix[g == r, None])
        assert np.max(terms) < 0
        # 直接逐步更新无方向的平方质量。重标度以免旧段丢失。
        mag = 0.0
        exp = 0
        by_target = []
        for t, (alpha, *_) in enumerate(seq):
            mag *= alpha * alpha
            if g[t] == r:
                mag += np.ldexp(1.0, -exp)
            if mag > 0:
                mag, power = np.frexp(mag)
                exp += int(power)
            if t >= lo:
                by_target.append(log(mag) + exp * log(2))
        assert max(abs(np.logaddexp.reduce(terms, axis=0) - by_target)) < 1e-9
        return np.logaddexp.reduce(terms.ravel()) / log(10)

    gate = np.array([only_gate(r) for r in range(6)])
    by_point = (2 * a + np.log(np.square(v).sum(axis=2))) / log(10)
    print(
        "相邻两段在同一读点上最小 log10 能量差",
        np.min(np.diff(by_point, axis=0), axis=1),
    )
    assert np.all(np.diff(by_point, axis=0) > 0)
    assert np.all(np.diff(gate) > 0) and np.all(np.diff(gate - np.log10(n)) > 0)
    print("段号、计入写入数、原法平方和、log10平方和、按枚、仅衰减、去掉衰减、后者按枚")
    for j in range(6):
        print(
            j + 64,
            n[j],
            f"{re[j]:.6g}",
            *(
                f"{r:.9f}"
                for r in (
                    le[j],
                    le[j] - log10(n[j]),
                    gate[j],
                    dx[j],
                    dx[j] - log10(n[j]),
                )
            ),
        )
    for label, values in [
        ("稳定", le),
        ("稳定/枚", le - np.log10(n)),
        ("仅衰减", gate),
        ("衰减/枚", gate - np.log10(n)),
        ("去衰减", dx),
        ("去衰减/枚", dx - np.log10(n)),
    ]:
        print(label, (64 + np.argsort(-values)).tolist())
    print("目标自身平方和 log10", log10(np.square(out[lo:hi]).sum()))
    for r in range(6):
        peak = np.max(np.log10(np.max(abs(v[r]), axis=1)) + a[r] / log(10))
        print("段", 64 + r, "最大分量 log10", round(peak, 4))
    print(
        "每个读点首选段及个数",
        np.bincount(
            np.argmax(2 * a + np.log(np.square(v).sum(axis=2)), axis=0), minlength=6
        ).tolist(),
    )


if __name__ == "__main__":
    if not __debug__ or len(argv) != 3:
        raise SystemExit(__doc__)
    report(*map(Path, argv[1:]))
