"""摘要中的后者，固定四版、两个读点、第一层第 0 头。仅原始头输出。
python -B -X utf8 check_latter_head.py 文章.pdf tokenizer.json
"""

from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from sys import argv

from check_first_head import norm
from check_latter_text import inspect
from check_liang_head import update, propagate, change_only_value
from check_named_effect import tokens
from check_xiao_head import first_head_slice, MODEL, prepare, windows, direct, np

PRIOR = "742cb63164a331d77b89bd0ac6117a91a392c1fe028d6c0366e7db2a03db6385"
IDS = "34dc0730733acf971632a53762719ca600334b7349de9ef4ec6a16e86a0d6b08"
SLICE = "2b6b55c4bd8e8504d56339726ed756f33d4c006cd0f27b7af64acf23fd88b4a4"


def reverse(q, seq):
    r = q.copy()
    for a, b, _, k, _ in reversed(seq):
        r = a * (r - b * (r @ k) * k)
    return r


def pair(a, b):
    return [norm(a), norm(b), a @ b / (norm(a) * norm(b)), norm(a - b)]


def distortion(a, b):
    """事后界限。只核同一个二维平面的变换，未拟合阅读器。"""
    a, b = a / norm(a), b / norm(b)
    cos = a @ b
    assert 0 < cos < 1
    wall = np.sqrt((1 + cos) / (1 - cos))
    v = (a - b) / norm(a - b)

    def dot(k):
        x, y = (z + (k - 1) * (z @ v) * v for z in (a, b))
        return x @ y

    assert dot(wall * 0.99) > 0 > dot(wall * 1.01)
    assert abs(dot(wall)) < 1e-9
    return wall


def measure(seq, outs, diff, h):
    for fixed in (False, True):
        rows = []
        bare = []
        for u in range(2):
            # 固定查询时两边都取原版（latter）在该读点的查询。
            q = seq[0, 0 if fixed else u][h][2]
            local = seq[0, u][70 : h + 1]
            x = q @ propagate(diff, local)
            y = reverse(q, local) @ diff
            assert norm(x) > 0 and norm(y - x) < 1e-10 * norm(x)
            alph = np.prod([s[0] for s in local])
            z = reverse(q, [(1, *step[1:]) for step in local]) @ diff
            assert norm(x - alph * z) < 1e-10 * norm(x)
            rows.append(x)
            bare.append(z)
        print(
            h,
            "固定原查询" if fixed else "实际查询",
            "范数、范数、余弦、交互范数",
            pair(*rows),
            "除去70起衰减",
            pair(*bare),
        )
        if fixed:
            continue
        print("换向所需条件数下界", distortion(*rows))
        out = {k: val[h] for k, val in outs.items()}
        print("直接相减", [norm(out[0, u] - out[1, u]) for u in range(2)])
        # 稳定按一处选择已固定的相邻对取差，另两种比较直接核。
        same, other = [], []
        for i, j in combinations(out, 2):
            n = norm(out[i] - out[j])
            if i[1] == j[1]:
                n = norm(rows[i[1]])
            (same if sum(i) % 2 == sum(j) % 2 else other).append(n)
        print("同答、异答", same, other, "最大同答小于最小异答", max(same) < min(other))
        print("按答案聚类所需双向伸缩比下界", max(same) / min(other))
        # 原查询下仅替换第74枚的值，其他操作（含读取）全用该顺序的原选择。
        dv = []
        for p in range(2):
            base = seq[p, 0]
            dx = change_only_value(base, seq[p, 1], 74)
            dv.append(base[h][2] @ propagate(dx, base[75 : h + 1]))
        assert np.array_equal(*dv)
        print("单值变化与跨顺序之差", norm(dv[0]), norm(dv[0] - dv[1]))


def run(pdf, token):
    assert (
        sha256(Path(__file__).with_name("摘要后者-读头前.md").read_bytes()).hexdigest()
        == PRIOR
    )
    rows, tk = inspect(pdf, token)
    ids = {k: np.asarray(tokens(tk, v), dtype="<i4") for k, v in rows.items()}
    data = np.stack(list(ids.values()))
    assert sha256(data.tobytes()).hexdigest() == IDS
    print("词号摘要", IDS)
    w, size, digest = first_head_slice(MODEL, data)
    assert size == (57, 912390) and digest == SLICE
    step = cache(prepare(w))
    seq = {k: [step(t) for t in windows(x)] for k, x in ids.items()}
    # 不同顺序到第 69 枚退出卷积，末端读取不能偷看两版之外的中间状态。
    assert all(seq[0, u][i] is seq[1, u][i] for i in range(70, 76) for u in range(2))
    assert all(seq[p, 0][i] is seq[p, 1][i] for i in range(74) for p in range(2))
    outs = {k: direct(x, w) for k, x in ids.items()}
    before = []
    err = []
    for k, row in seq.items():
        s = np.zeros((128, 128))
        for i, step_i in enumerate(row):
            s = update(s, step_i)
            if i == 69 and k[1] == 0:
                before.append(s.copy())
            err.append(norm(outs[k][i] - step_i[2] @ s))
    assert max(err) < 1e-12
    diff = before[0] - before[1]
    # 对两份状态之差另作一次逐步递推，避开末端直接相减。
    diff2 = np.zeros_like(diff)
    a = np.zeros_like(diff)
    for step0, step1 in zip(seq[0, 0][:70], seq[1, 0][:70], strict=True):
        alpha, beta, _, key, val = step0
        aa, bb, _, kk, vv = step1
        diff2 = alpha * (diff2 - beta * np.outer(key, key @ diff2))
        if step0 is not step1:
            diff2 += (alpha - aa) * a
            diff2 += beta * np.outer(key, val - alpha * (key @ a))
            diff2 -= bb * np.outer(kk, vv - aa * (kk @ a))
        a = update(a, step1)
    assert norm(diff - diff2) < norm(diff) * 1e-12
    print(
        "四元组、逐步最大绝对差、69处状态差",
        step.cache_info().currsize,
        max(err),
        norm(diff),
    )
    for h in (74, 75):
        measure(seq, outs, diff, h)
    return size, digest


if __name__ == "__main__":
    if not __debug__ or len(argv) != 3:
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
