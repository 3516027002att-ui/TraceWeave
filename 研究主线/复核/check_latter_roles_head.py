"""只读既定首层单头。20 条 76 枚输入，用局部差分消除两次末态相减的数值问题。
python -B -X utf8 check_latter_roles_head.py 成稿.pdf tokenizer.json
"""

from functools import cache
from hashlib import sha256
from math import log10
from pathlib import Path
from sys import argv
from check_latter_binding import run as text_control
from check_latter_head import reverse
from check_latter_pooling import TABLE
from check_first_head import norm
from check_liang_head import update, propagate
from check_xiao_head import np, MODEL, first_head_slice, prepare, windows

PROMISE = "b1f9d9d0858a4bd107ec9bdfc41b305461793b0044edfd311317d10f546e3207"


def local_delta(base, alt, j):
    # 第 j 枚最多改变 j..j+3 的操作。先在短窗内计算，随后只传差。
    pos = [k for k, (a, b) in enumerate(zip(base, alt, strict=True)) if a is not b]
    assert pos == list(range(j, j + 4))
    s = np.zeros((128, 128))
    for p in base[:j]:
        s = update(s, p)
    other = s.copy()
    delta = np.zeros_like(s)
    for x, y in zip(base[j : j + 4], alt[j : j + 4], strict=True):
        f, b, _, key, v = x
        g, c, _, k, w = y
        delta = propagate(delta, [x]) + (f - g) * other
        delta += b * np.outer(key, v - f * (key @ other)) - c * np.outer(
            k, w - g * (k @ other)
        )
        s = update(s, x)
        other = update(other, y)
    assert norm(delta) > 0 and norm(delta - (s - other)) / norm(delta) < 1e-9
    return delta, s - other


def run(pdf, token):
    assert (
        sha256(
            Path(__file__).with_name("摘要名称与内容-读头前.md").read_bytes()
        ).hexdigest()
        == PROMISE
    )
    data, where = text_control(pdf, token)
    ids = {k: np.array(v, dtype="<i4") for k, v in data.items()}
    mat = np.stack(list(ids.values()))
    assert mat.shape == (20, 76)
    assert (
        sha256(mat.tobytes()).hexdigest()
        == "1256bef09c55df2ab64e9c773f8e8e5641254e2d85efa9dafb1c759737f794a3"
    )
    w, size, sha = first_head_slice(MODEL, mat)
    assert (
        size == (76, 951302)
        and sha == "8c8cb7a6a7d9f31eb450c61218542ca7f64cdd6c3da6bd99545bf593cd239542"
    )
    step = cache(prepare(w))
    seq = {k: tuple(step(t) for t in windows(v)) for k, v in ids.items()}
    print(
        "词号与权重摘要",
        sha256(mat.tobytes()).hexdigest(),
        size,
        sha,
        step.cache_info().currsize,
    )
    errors = []
    for point in (74, 75):
        logratio = {}
        for k, sites in enumerate(where):
            for key, j in sites.items():
                obs = []
                for u in (0, 1):
                    base = seq[k, u, "base"]
                    alt = seq[k, u, key]
                    delta, other = local_delta(base, alt, j)
                    tail = base[j + 4 : point + 1]
                    q = base[point][2]
                    a = q @ propagate(delta, tail)
                    b = reverse(q, tail) @ other
                    if not norm(a):
                        raise ArithmeticError("未决，零响应")
                    err = norm(a - b) / norm(a)
                    if not err < 1e-9:
                        raise ArithmeticError("未决，正反递推不符")
                    errors.append(err)
                    obs.append(norm(a))
                    assert abs(norm(a) / TABLE[k, key][(point - 74) * 2 + u] - 1) < 1e-8
                r = log10(obs[0]) - log10(obs[1])
                logratio[k, key] = r
                print(point, k, key, j, "%.10g %.10g %.10g" % (*obs, r))
        r = logratio
        print(
            "后项减前项，说明/名称相关",
            point,
            r[0, "f"] - r[0, "p"],
            r[1, "p"] - r[1, "f"],
            r[0, "n"] - r[0, "p"],
            r[1, "p"] - r[1, "n"],
        )
        print(
            "同编辑移到第二位时的增量",
            point,
            {z: r[k, z] - r[1 - k, z] for z, k in (("p", 1), ("f", 0), ("n", 0))},
        )
        print("同位名称减提及", point, r[0, "n"] - r[2, "n"])
    print("最大相对偏差", max(errors))


if __name__ == "__main__":
    if not __debug__ or len(argv) != 3:
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
