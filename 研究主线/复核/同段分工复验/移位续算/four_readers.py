"""四个本地检查点的 20 格前缀实验。只适用于指定模型和输入，单线程离线。
python -B -X utf8 four_readers.py qwen --save <不存在的文件>
有效参数为 qwen, dec, bloom, smol。依次单独运行。见四模型同题-看输出前.md。
"""

import argparse
from collections import Counter
from hashlib import sha256, file_digest
from itertools import product
import json
import math
import os
from pathlib import Path
import time

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
)

import numpy as np
import psutil
import tokenizers

PLAN = "2552dfbe37009141f03ead59b211c59b3ad702208b5888e8d93481a3262e51e3"
FOLDERS = {
    "qwen": "Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "dec": "models--Mapika--decider-0.8b/snapshots/1ea54127d3bd52f6d753d9257b32a6380b873907",
    "bloom": "bigscience/bloom-560m/ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971",
    "smol": "HuggingFaceTB/SmolLM2-360M-Instruct/a10cc1512eabd3dde888204e902eca88bddb4951",
}
HASH = {
    "qwen": "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c",
    "dec": "6926f82ef7e9ea408ad881555204daa6bb694ca82509c4d1514b7be2e713563d",
    "bloom": "a8702498162c95d68d2724e7f333c83d7be08de81cfc091455c38730682116d3",
    "smol": "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e",
}
COLS = ["00", "01", "10", "11", "source"]
ROWS = ["00", "01", "10", "11"]
OPINIONS = ("反对", "赞成")
GROUPS = ("云组", "山组")


def question(row, col):
    o, p = map(int, row)
    stem = f"名单顺序是{GROUPS[o]}、{GROUPS[1 - o]}。只采纳{'前后'[p]}者的意见。"
    if col == "source":
        return stem, "最终采纳的组是", GROUPS
    u, v = (OPINIONS[int(k)] for k in col)
    return stem, f"云组投{u}票，山组投{v}票。最终采纳的意见是", OPINIONS


class PrefixTree:
    """逐行建树，每个相同的完整前缀只在本模型计算一次。"""

    def __init__(self, folder):
        t = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))

        def enc(s):
            return tuple(t.encode(s, add_special_tokens=False).ids)

        self.index = {}
        self.records = []
        self.targets = {}
        stems = []
        for row, col in product(ROWS, COLS):
            stem, tail, words = question(row, col)
            prompt = enc(stem + tail)
            assert prompt[: len(enc(stem))] == enc(stem)
            if col == "source":
                stems.append(enc(stem))
            paths = []
            for word in words:
                full = enc(stem + tail + word)
                assert full[: len(prompt)] == prompt and len(full) > len(prompt)
                for i in range(1, len(full)):
                    self.index.setdefault(full[:i], len(self.index))
                path = [
                    (self.index[full[:i]], full[i])
                    for i in range(len(prompt), len(full))
                ]
                paths.append(path)
                for node, _ in path:
                    self.targets.setdefault(node, len(self.targets))
            self.records.append([row, col, len(prompt), paths])
        cut = next(i for i, (x, y) in enumerate(zip(*stems[:2], strict=True)) if x != y)
        assert cut > 0 and stems[2][:cut] == stems[3][:cut]
        self.ctrl = [self.index[s[:cut]] for s in stems]
        self.take = [self.index[s] for s in stems]
        self.ids = np.array([s[-1] for s in self.index])
        self.pos = np.array([len(s) - 1 for s in self.index])
        self.parent = np.array([self.index.get(s[:-1], -1) for s in self.index])
        self.uses = Counter(self.parent)
        self.forbidden = np.ones((len(self.ids), len(self.ids)), dtype=bool)
        for s, i in self.index.items():
            self.forbidden[i, [self.index[s[:j]] for j in range(1, len(s) + 1)]] = False
        assert (self.forbidden.sum(axis=1) == len(self.ids) - self.pos - 1).all()


class Weights:
    def __init__(self, f, family):
        self.f = f
        n = int.from_bytes(f.read(8), "little")
        self.meta = json.loads(f.read(n))
        self.start = n + 8
        self.prefix = {
            "dec": "model.language_model.",
            "qwen": "model.language_model.",
            "smol": "model.",
            "bloom": "",
        }[family]
        self.embed = (
            "word_embeddings.weight" if family == "bloom" else "embed_tokens.weight"
        )
        self.vocab = self.meta[self.prefix + self.embed]["shape"][0]
        self.count = 0
        self.read = set()

    def __call__(self, key, first=0, n=None):
        t = self.meta[self.prefix + key]
        self.read.add(self.prefix + key)
        rows, *dims = t["shape"]
        start, end = t["data_offsets"]
        item = {"F16": 2, "BF16": 2, "F32": 4}[t["dtype"]]
        size = item * math.prod(dims)
        assert rows * size == end - start
        if n is None:
            n = rows - first
        assert 0 <= first < first + n <= rows
        self.f.seek(self.start + start + first * size)
        blob = self.f.read(n * size)
        self.count += len(blob)
        assert len(blob) == n * size
        if t["dtype"] == "BF16":
            x = np.frombuffer(blob, "<u2").astype("<u4")
            x <<= 16
            x = x.view("<f4")
        else:
            x = np.frombuffer(blob, "<f" + str(item)).astype("f4", copy=False)
        return x.reshape(n, *dims)


def rms(x, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def sigmoid(x):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


def rope(x, phase):
    r = phase.shape[-1]
    u, v = x[:, :, :r], x[:, :, r : 2 * r]
    c, s = np.cos(phase), np.sin(phase)
    return np.concatenate([u * c - v * s, v * c + u * s, x[:, :, 2 * r :]], axis=2)


def attention(tree, q, k, v, bloom=False):
    # 每个头独立乘，避免构造 15 份完整掩码。树上每一行只看祖先和自己。
    heads = q.shape[1]
    group = heads // k.shape[1]
    out = np.empty_like(q)
    for j in range(heads):
        z = (q[:, j] @ k[:, j // group].T) / math.sqrt(q.shape[-1])
        if bloom:
            z += tree.pos[None, :] * 2 ** (-(j + 1) / 2)
        z[tree.forbidden] = -np.inf
        z -= z.max(axis=1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(axis=1, keepdims=True)
        out[:, j] = z @ v[:, j // group]
    return out.reshape(len(q), -1)


def bloom_block(tree, x, get):
    def ln(x, key):
        return rms(x - x.mean(-1, keepdims=True), 1e-5) * get(key + ".weight") + get(
            key + ".bias"
        )

    def proj(x, key):
        return x @ get(key + ".weight").T + get(key + ".bias")

    y = ln(x, "input_layernorm")
    mix = proj(y, "self_attention.query_key_value").reshape(len(x), 16, 3, 64)
    x = x + proj(
        attention(tree, mix[:, :, 0], mix[:, :, 1], mix[:, :, 2], True),
        "self_attention.dense",
    )
    z = proj(ln(x, "post_attention_layernorm"), "mlp.dense_h_to_4h")
    z = z * 0.5 * (1 + np.tanh(0.79788456 * z * (1 + 0.044715 * z * z)))
    return x + proj(z, "mlp.dense_4h_to_h")


def gated(tree, x, get):
    # 最多在有分叉的地方暂存额外状态。最后一个孩子可以直接使用父状态。
    mix = x @ get("in_proj_qkv.weight").T
    conv = get("conv1d.weight")[:, 0]
    s = mix * conv[:, 3]
    p = tree.parent
    for j in (2, 1, 0):
        use = p >= 0
        s[use] += mix[p[use]] * conv[:, j]
        p = np.where(use, tree.parent[p], -1)
    del mix
    s *= sigmoid(s)
    q, k, v = np.split(s.reshape(len(x), 48, 128), 3, axis=1)
    for part in (q, k):
        part /= np.sqrt((part * part).sum(-1, keepdims=True) + 1e-6)
    q /= math.sqrt(128)
    beta = sigmoid(x @ get("in_proj_b.weight").T)
    a = x @ get("in_proj_a.weight").T + get("dt_bias")
    decay = np.exp(-np.exp(get("A_log")) * np.logaddexp(0, a))
    pending = {}
    left = tree.uses.copy()
    y = np.empty_like(q)
    for i, prev in enumerate(tree.parent):
        left[prev] -= 1
        if prev < 0:
            state = np.zeros((16, 128, 128), dtype="f4")
        else:
            state = pending[prev].copy() if left[prev] else pending.pop(prev)
        state *= decay[i, :, None, None]
        delta = (v[i] - np.einsum("hd,hdv->hv", k[i], state)) * beta[i, :, None]
        state += k[i, :, :, None] * delta[:, None, :]
        y[i] = np.einsum("hd,hdv->hv", q[i], state)
        if left[i]:
            pending[i] = state
    assert not pending
    z = x @ get("in_proj_z.weight").T
    u = (rms(y) * get("norm.weight")).reshape(len(x), -1)
    return (u * (z * sigmoid(z))) @ get("out_proj.weight").T


def decoder_block(tree, x, get, hybrid, linear, eps):
    def norm(x, key):
        return rms(x, eps) * (int(hybrid) + get(key + ".weight"))

    y = norm(x, "input_layernorm")
    if linear:
        x = x + gated(tree, y, lambda k: get("linear_attn." + k))
    else:

        def proj(key):
            return y @ get("self_attn." + key + "_proj.weight").T

        d = 256 if hybrid else 64
        k, v = [proj(a).reshape(len(x), -1, d) for a in ("k", "v")]
        if hybrid:
            q, g = np.split(proj("q").reshape(len(x), 8, 512), 2, axis=2)
            q = norm(q, "self_attn.q_norm")
            k = norm(k, "self_attn.k_norm")
        else:
            q = proj("q").reshape(len(x), 15, 64)
        # 纯文本位置相同，Qwen 只旋转头的前 64 个坐标。
        theta = 1e7 if hybrid else 1e5
        phase = tree.pos[:, None, None].astype("f4") * (
            1 / theta ** (np.arange(32, dtype="f4") / 32)
        )
        y = attention(tree, rope(q, phase), rope(k, phase), v)
        if hybrid:
            y *= sigmoid(g.reshape(len(x), -1))
        x = x + y @ get("self_attn.o_proj.weight").T
    y = norm(x, "post_attention_layernorm")
    z = y @ get("mlp.gate_proj.weight").T
    z *= sigmoid(z)
    z *= y @ get("mlp.up_proj.weight").T
    return x + z @ get("mlp.down_proj.weight").T


def geometry(tree, x):
    # 保存全部六对距离。另一实现只用这六个数，也能复算三个正交对比。
    u = x[tree.take].astype("f8")
    v = x[tree.ctrl].astype("f8")
    h = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]], dtype="f8") / 4
    eff = np.sum((h @ u) ** 2, axis=1)
    d2 = np.sum((u[:, None] - u[None, :]) ** 2, axis=2)
    assert np.max(np.abs(h[2] @ v)) < 1e-9
    assert np.allclose(eff, -np.diag(h @ d2 @ h.T) / 2, atol=1e-8)
    return dict(
        squared_effects=eff.tolist(),
        d2=d2.tolist(),
        pre_interaction=float(np.linalg.norm(h[2] @ v)),
        gram=(u @ u.T).tolist(),
        prefix_norms=np.linalg.norm(u, axis=1).tolist(),
    )


def scores(w, tree, states):
    # 按词表分块归一化，保留每枚续词的条件对数概率，不对长度取平均。
    wanted = {
        token for _, _, _, paths in tree.records for path in paths for _, token in path
    }
    cache = {}
    logz = np.full(len(states), -np.inf, dtype="f8")
    for i in range(0, w.vocab, 2048):
        weight = w(w.embed, i, min(2048, w.vocab - i))
        z = (states @ weight.T).astype("f8")
        for k in wanted:
            if i <= k < i + len(weight):
                cache[k] = z[:, k - i].copy()
        high = z.max(1)
        logz = np.logaddexp(logz, high + np.log(np.exp(z - high[:, None]).sum(1)))
    entries = []
    for row, col, n, paths in tree.records:
        lp = []
        ids = []
        for path in paths:
            ids.append([t for _, t in path])
            lp.append(
                [
                    float(cache[t][tree.targets[i]] - logz[tree.targets[i]])
                    for i, t in path
                ]
            )
        entries.append(
            dict(
                row=row,
                col=col,
                length=n,
                ids=ids,
                logp=lp,
                difference=sum(lp[1]) - sum(lp[0]),
            )
        )
    return entries


def run_model(w, tree, key, raw, check):
    cfg = raw.get("text_config", raw)
    family = key in ("qwen", "dec")
    bloom = key == "bloom"
    if bloom:
        assert cfg["n_layer"] == 24 and cfg["num_attention_heads"] == 16
        assert not cfg["apply_residual_connection_post_layernorm"]
        assert cfg["layer_norm_epsilon"] == 1e-5
        layers = 24
    else:
        layers = cfg["num_hidden_layers"]
        eps = cfg["rms_norm_eps"]
        assert cfg["tie_word_embeddings"] and cfg["hidden_act"] == "silu"
        if family:
            assert layers == 24 and cfg["linear_conv_kernel_dim"] == 4 and eps == 1e-6
            assert cfg["rope_parameters"]["partial_rotary_factor"] == 0.25
            assert cfg["rope_parameters"]["rope_theta"] == 1e7
            assert (
                cfg["layer_types"]
                == (["linear_attention"] * 3 + ["full_attention"]) * 6
            )
        else:
            assert (
                layers == 32
                and cfg["rope_theta"] == 1e5
                and not cfg["rope_interleaved"]
            )
    assert w.vocab == cfg["vocab_size"]
    ids, ix = np.unique(tree.ids, return_inverse=True)
    x = np.vstack([w(w.embed, int(k), 1) for k in ids])[ix]
    if bloom:
        x = rms(x - x.mean(-1, keepdims=True), 1e-5) * w(
            "word_embeddings_layernorm.weight"
        ) + w("word_embeddings_layernorm.bias")
    geo = {0: geometry(tree, x)}
    for j in range(layers):
        check()
        prefix = f"h.{j}." if bloom else f"layers.{j}."

        def get(k, p=prefix):
            return w(p + k)

        if bloom:
            x = bloom_block(tree, x, get)
        else:
            x = decoder_block(tree, x, get, family, family and j % 4 != 3, eps)
        assert np.isfinite(x).all() and x.dtype == np.float32
        if j + 1 in (1, layers // 2, layers):
            geo[j + 1] = geometry(tree, x)
    z = x[list(tree.targets)]
    z = (
        rms(z - z.mean(-1, keepdims=True), 1e-5) * w("ln_f.weight") + w("ln_f.bias")
        if bloom
        else rms(z, eps) * (int(family) + w("norm.weight"))
    )
    obs = scores(w, tree, z)
    expected = {s for s in w.meta if s.startswith(w.prefix) and s != "__metadata__"}
    assert expected == w.read, (expected - w.read, w.read - expected)
    return geo, obs


def main():
    if not __debug__:
        raise SystemExit("保留断言")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("key", choices=FOLDERS)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--save", type=Path, required=True)
    args = ap.parse_args()
    if args.save.exists():
        raise FileExistsError(args.save)
    t0 = time.perf_counter()
    avail = []

    def check():
        free = psutil.virtual_memory().available / 2**20
        avail.append(free)
        if free < 220:
            raise MemoryError("停止，系统可用内存不足 220 MiB")

    check()
    assert (
        sha256(
            Path(__file__).with_name("四模型同题-看输出前.md").read_bytes()
        ).hexdigest()
        == PLAN
    )
    key = args.key
    root = (
        Path.home() / ".cache/huggingface/hub"
        if key == "dec"
        else Path("D:/model/OpenO1")
    )
    folder = args.folder or root / FOLDERS[key]
    cfg = folder / "config.json"
    raw = json.loads(cfg.read_text("utf8"))
    tok = folder / "tokenizer.json"
    tree = PrefixTree(folder)
    check()
    (file,) = folder.glob("*.safetensors")
    with file.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    assert digest == HASH[key]
    check()
    with file.open("rb") as f:
        w = Weights(f, key)
        geo, obs = run_model(w, tree, key, raw, check)
    check()
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    meta = dict(
        model=key,
        revision=FOLDERS[key],
        plan=PLAN,
        weight_hash=digest,
        config_hash=sha256(cfg.read_bytes()).hexdigest(),
        tok_hash=sha256(tok.read_bytes()).hexdigest(),
        program=sha256(Path(__file__).read_bytes()).hexdigest(),
        numpy=np.__version__,
        tokenizers=tokenizers.__version__,
        nodes=len(tree.ids),
        positions=len(tree.targets),
        input_positions=sum(n for _, _, n, _ in tree.records),
        weight_bytes=w.count,
        layer_check_min_free_mib=min(avail),
        seconds=time.perf_counter() - t0,
        peak_working_set_bytes=peak,
    )
    obj = dict(meta=meta, geometry=geo, answers=obs)
    out = (
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    with args.save.open("xb") as f:
        f.write(out)
    print(
        key,
        "不同前缀、取分位置",
        len(tree.ids),
        len(tree.targets),
        "峰值工作集字节",
        peak,
        "观测可用内存下限 MiB",
        round(min(avail), 1),
        "耗时",
        round(meta["seconds"], 2),
        "输出",
        sha256(out).hexdigest(),
    )


if __name__ == "__main__":
    main()
