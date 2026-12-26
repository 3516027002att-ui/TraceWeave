"""只读 Qwen3.5-0.8B-Base 第一层第 0 个头及其余衰减门。
四份成本表，NumPy 浮点参考计算，非整网输出。依赖 numpy 和 tokenizers。
python -B -X utf8 check_first_head.py [模型文件夹]
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
from tokenizers import Tokenizer

REV = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
MODEL = Path("D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base") / REV
WFILE = "model.safetensors-00001-of-00001.safetensors"
PREFIX = "model.language_model."
BLOCK = "layers.0.linear_attn."
PAIRS = list(product((0, 1), repeat=2))
STOPS = (67, 68, 74, 75, 78, 83, 84, 106)


def inputs(folder):
    tok = folder/"tokenizer.json"
    if sha256(tok.read_bytes()).hexdigest() != "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927":
        raise ValueError("tokenizer 版本改变")
    t = Tokenizer.from_file(str(tok))
    src = (Path(__file__).parents[1]/"从后文找回被配错的依据.md").read_text(encoding="utf-8")
    x = [s[2:] for s in src.splitlines() if s.startswith("> ") and ("我在复核稿" in s or "一号表" in s)]
    assert len(x) == 5
    rows = [x[0]+x[1+i][3:]+x[3+j][3:] for i, j in PAIRS]
    ids = np.array([t.encode(row, add_special_tokens=False).ids for row in rows])
    assert ids.shape == (4, 107) and all(Counter(row) == Counter(ids[0]) for row in ids)
    assert list(np.flatnonzero(ids[0] != ids[2])) == [45, 46, 51, 52, 59, 60, 65, 66]
    assert list(np.flatnonzero(ids[0] != ids[1])) == [68, 75]
    assert sha256(ids.astype("<i4").tobytes()).hexdigest() == "a2c35ae3630a7d788c475e9af22d446e0ef403d88528f351800683a67e4d6984"
    return ids


def weights(folder, ids, head=0):
    assert head in (0,8)
    cfg = json.loads((folder/"config.json").read_text(encoding="utf8"))["text_config"]
    assert cfg["linear_conv_kernel_dim"] == 4 and cfg["layer_types"][0] == "linear_attention"
    assert cfg["linear_num_value_heads"] == cfg["linear_num_key_heads"] == 16
    assert cfg["linear_key_head_dim"] == cfg["linear_value_head_dim"] == 128
    assert cfg["rms_norm_eps"] == 1e-6 and cfg["hidden_act"] == "silu"
    check = json.loads((folder/"openo1-checksums.json").read_text(encoding="utf8"))
    assert check["revision"] == REV and (folder/WFILE).stat().st_size == 1746942600
    tokens = sorted(int(x) for x in set(ids.ravel()))
    h, n = sha256(), 0
    with (folder/WFILE).open("rb") as f:
        off = 8+int.from_bytes(f.read(8), "little")
        assert off == 59848
        meta = json.loads(f.read(off-8))

        def get(name, i, count):
            nonlocal n
            t = meta[PREFIX+name]
            assert t["dtype"] in ("F32", "BF16")
            size = 4 if t["dtype"] == "F32" else 2
            length = size*int(np.prod(t["shape"][1:]))
            l, r = t["data_offsets"]
            assert l+length*t["shape"][0] == r and 0 <= i <= t["shape"][0]-count
            f.seek(off+l+i*length)
            blob = f.read(count*length)
            assert len(blob) == count*length
            h.update(blob)
            n += len(blob)
            if size == 2:
                vals = (np.frombuffer(blob, "<u2").astype("<u4") << 16).view("<f4")
            else:
                vals = np.frombuffer(blob, "<f4")
            return vals.astype("float64").reshape(count, *t["shape"][1:])

        def three(name):
            return np.vstack([get(BLOCK+name+".weight", i*2048+128*head, 128) for i in range(3)])

        result = dict(E=np.vstack([get("embed_tokens.weight", i, 1) for i in tokens]), tokens=np.array(tokens),
                      norm=get("layers.0.input_layernorm.weight", 0, 1024), weight=three("in_proj_qkv"),
                      conv=three("conv1d")[:, 0], wa=get(BLOCK+"in_proj_a.weight", head, 1)[0],
                      wb=get(BLOCK+"in_proj_b.weight", head, 1)[0], alog=get(BLOCK+"A_log", head, 1)[0],
                      dt=get(BLOCK+"dt_bias", head, 1)[0])
    print("不同 ID、读取权重字节、切片 SHA256", len(tokens), n, h.hexdigest())
    if head == 0:
        assert h.hexdigest() == "89e21869f23e440b4c1c3d2f3014498aa01bf1cfa87ba2a9e5db2aac6b6266b1"
    else:
        assert h.hexdigest() == "94fadb5dbd14a0cf0324c07c1e8f9df035d3a70e0a4f9aff35e988b5a8bd6d66"
    print("输入 ID SHA256", sha256(ids.astype("<i4").tobytes()).hexdigest())
    return result


def unit(v):
    return v/np.sqrt((v*v).sum(axis=-1, keepdims=True)+1e-6)


def direct(ids, W):
    # 每条独立计算，先投影，再对每一通道单独做一维卷积。
    e = W["E"][np.searchsorted(W["tokens"], ids)]
    x = e*(1+W["norm"])/np.sqrt((e**2).mean(axis=-1, keepdims=True)+1e-6)
    pre = x@W["weight"].T
    arr = np.stack([np.convolve(c, f[::-1], "full")[:len(x)]
                    for c, f in zip(pre.T, W["conv"], strict=True)], axis=1)
    q, k, v = np.split(arr/(1+np.exp(-arr)), 3, axis=1)
    q = unit(q)/np.sqrt(128)
    k = unit(k)
    alpha = np.exp(-np.exp(W["alog"])*np.logaddexp(0, x@W["wa"]+W["dt"]))
    beta = 1/(1+np.exp(-(x@W["wb"])))
    s = np.zeros((128, 128))
    out = []
    for i in range(len(x)):
        s = s*alpha[i]
        s += np.outer(k[i], (v[i]-(s*k[i, :, None]).sum(axis=0))*beta[i])
        out.append((s*q[i, :, None]).sum(axis=0))
    return np.array(out)


def windows(ids):
    return [tuple(int(t) for t in row) for row in
            np.lib.stride_tricks.sliding_window_view(np.pad(ids, (3, 0), constant_values=-1), 4)]


def prepare(W):
    e = W["E"]
    x = (e/np.sqrt((e*e).mean(1, keepdims=True)+1e-6))*(1+W["norm"])
    projected = {int(tok): W["weight"]@row for tok, row in zip(W["tokens"], x)}
    projected[-1] = np.zeros(384)
    w = {int(tok): row for tok, row in zip(W["tokens"], x)}

    def local(t):
        x = w[t[-1]]
        u = sum(W["conv"][:, j]*projected[t[j]] for j in range(4))
        q, k, v = np.split(u/(1+np.exp(-u)), 3)
        alpha = (1+np.exp(W["wa"]@x+W["dt"]))**(-np.exp(W["alog"]))
        beta = 1/(1+np.exp(-W["wb"]@x))
        return alpha, beta, unit(q)/np.sqrt(128), unit(k), v
    return local


def run_local(steps):
    s = np.zeros((128, 128))
    out = []
    for alpha, beta, q, k, v in steps:
        s = alpha*s+beta*np.outer(k, v-alpha*(k@s))
        out.append(q@s)
    return np.array(out)


def delta(pair_a, pair_b, initial=None):
    # 每次只要局部参数相同，直接传递上一步的差。否则在共同背景上展开新的差。
    ref = np.zeros((128, 128)) if initial is None else initial.copy()
    ds = np.zeros_like(ref)
    bound = None
    out, cert = [], []
    for p, b in zip(pair_a, pair_b, strict=True):
        alpha, beta, q, k, v = p
        aa, bb, qq, kk, vv = b
        ds = alpha*(ds-beta*np.outer(k, k@ds))
        if p is not b:
            ds += (alpha-aa)*ref + beta*np.outer(k, v-alpha*(k@ref)) - bb*np.outer(kk, vv-aa*(kk@ref))
            bound = norm(ds)
        else:
            bound = alpha*(bound or 0)
        ref = aa*ref+bb*np.outer(kk, vv-aa*(kk@ref))
        out.append(q@ds+(q-qq)@ref)
        cert.append(bound*norm(q)+norm(q-qq)*norm(ref))
        assert norm(out[-1]) <= cert[-1]*(1+1e-12)
    return np.array(out), np.array(cert)


def norm(x):
    return float(np.linalg.norm(x))


def split(steps, C):
    def state(code):
        s = np.zeros((128, 128))
        for alpha, beta, q, k, v in code[:68]:
            s = alpha*s+beta*np.outer(k, v-alpha*(k@s))
        return s

    def stream(x, code):
        res = []
        for alpha, beta, q, k, _ in code[68:]:
            x = alpha*(x-beta*np.outer(k,k@x))
            res.append(q@x)
        return np.array(res)

    s, t = state(steps[0]), state(steps[2])
    mean, diff = (s+t)/2, (s-t)/2
    old = sum(sign*stream(diff, code) for sign, code in zip((1,-1,1,-1),steps))/4
    local = (delta(steps[0][68:],steps[2][68:],mean)[0]-
             delta(steps[1][68:],steps[3][68:],mean)[0])/4
    for j in range(68,107):
        k = j-68
        denom = norm(C[j])+norm(old[k])+norm(local[k])
        assert norm(old[k]+local[k]-C[j]) <= 2e-10*denom
        if j in STOPS or j == 69:
            print(j, "固定入口、先前状态、总交互模长",
                  *(f"{norm(x):.7g}" for x in (local[k],old[k],C[j])))


def gate_bounds(folder, ids, W, steps):
    # 只读取余下的门投影。这里不取其他头的键、值、查询或后续层。
    with (folder/WFILE).open("rb") as f:
        off = 8+int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(off-8))
        h = sha256()
        def tail(name):
            record = meta[PREFIX+BLOCK+name]
            lo, hi = record["data_offsets"]
            assert record["shape"][0] == 16 and (hi-lo)%16 == 0
            f.seek(off+lo+(hi-lo)//16)
            blob = f.read(15*((hi-lo)//16))
            h.update(blob)
            if record["dtype"] == "BF16":
                vals = (np.frombuffer(blob, "<u2").astype("<u4")<<16).view("<f4")
            else:
                assert record["dtype"] == "F32"
                vals = np.frombuffer(blob, "<f4")
            return vals.astype("float64").reshape(15, *record["shape"][1:])
        wa = np.vstack((W["wa"], tail("in_proj_a.weight")))
        dt = np.r_[W["dt"], tail("dt_bias")]
        alog = np.r_[W["alog"], tail("A_log")]
    print("其余衰减门参数 SHA256",h.hexdigest())
    assert h.hexdigest() == "b50d39fc7e5c10dda9a8fbec52605b8be5a65c23f148ff2087f69f2a6cc64e86"
    e = W["E"][np.searchsorted(W["tokens"],ids[:2])]
    x = (e/np.sqrt((e*e).mean(-1,keepdims=True)+1e-6))*(1+W["norm"])
    loga = -np.exp(alog)*np.logaddexp(0,x@wa.T+dt)
    np.testing.assert_allclose(np.exp(loga[:,:,0]),[[z[0] for z in a] for a in steps[:2]], atol=1e-14)
    for j in (75,83,106):
        prod = np.exp(loga[:,70:j+1].sum(axis=1))
        print("70 到",j,"衰减乘积上界两个选表取大",np.array2string(prod.max(0),precision=4))
        assert np.argmax(prod.max(0)) == 8
        print("第 8 头的 1 减乘积",1-prod[:,8])


def check(folder=MODEL):
    ids = inputs(folder)
    w = weights(folder, ids)
    expected = np.stack([direct(row, w) for row in ids])
    opts = [windows(row) for row in ids]
    stage = [len(set(row)) for row in zip(*opts)]
    mixed = [i for i, c in enumerate(stage) if c == 4]
    print("每处可选局部数", Counter(stage), "格数", sum(stage), "不同窗口", len(set(sum(opts, []))), "重叠", mixed)
    assert mixed == [68, 69]
    local = prepare(w)
    cache = {t: local(t) for t in dict.fromkeys(sum(opts, []))}
    steps = [[cache[t] for t in opt] for opt in opts]
    obtained = np.stack([run_local(row) for row in steps])
    print("两种实现绝对误差最大值", np.max(abs(expected-obtained)))
    np.testing.assert_allclose(expected, obtained, atol=1e-12, rtol=1e-11)
    # 忽略两处同时变化，用只改变后一项的两个窗口顶替。
    impostor = run_local([steps[1 if i in mixed else 3][i] for i in range(len(steps[3]))])
    x0, x1, x2, x3 = obtained
    A, B = (x0+x1-x2-x3)/4, (x0-x1+x2-x3)/4
    C = (x0-x1-x2+x3)/4
    np.testing.assert_array_equal(C[:68], np.zeros_like(C[:68]))
    print("直接计算四份输出完全一样的后缀起点",
          1+max(np.flatnonzero(np.any(obtained != obtained[:1], axis=(0, 2)))))
    (da, ca), (db, cb), (dc, cc), (dd, cd) = [
        delta(steps[i], steps[j]) for i, j in ((0,2), (1,3), (0,1), (2,3))]
    for raw, prop in zip((x0-x2,x1-x3,x0-x1,x2-x3), (da,db,dc,dd), strict=True):
        np.testing.assert_allclose(raw, prop, atol=1e-17, rtol=1e-10)
    gap, _ = delta([steps[1 if i in mixed else 3][i] for i in range(len(steps[3]))], steps[3])
    print("重叠窗直接差与传播差的最大偏差", np.max(abs(gap-impostor+x3)))
    A, B, C = (da+db)/4, (dc+dd)/4, (da-db)/4
    for i in STOPS:
        vals = np.array([norm(f[i]) for f in (A, B, C)])
        variance = sum(vals**2)
        assert variance > 0
        assert abs(np.sqrt(variance)-norm(obtained[:, i]-obtained[:, i].mean(0))/2) <= 1e-16
        print(i, "模长", *(f"{z:.6g}" for z in vals), "交互份额", f"{vals[2]**2/variance:.9g}",
              "少两处绝对偏差", f"{norm(gap[i]):.6g}", "A上界", f"{max(ca[i], cb[i]):.6g}",
              "配对差最大", f"{max(norm(da[i]), norm(db[i])):.6g}",
              "输出最小模长", f"{min(map(norm, obtained[:,i])):.6g}")
    split(steps, C)
    gate_bounds(folder, ids, w, steps)
    return steps, obtained


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请启用断言")
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else MODEL)
