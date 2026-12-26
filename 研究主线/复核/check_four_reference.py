"""只核同一题中的一格，按 Transformers 的层对单条连续序列复算，不用前缀树。
python -B -X utf8 check_four_reference.py <四份结果所在文件夹> --save <新文件>
依赖 Windows 本机指定版本的 torch、transformers、safetensors，断网使用。
"""

import argparse
import gc
import json
import os
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
)
import psutil
import torch
from safetensors import safe_open
from tokenizers import Tokenizer


def memory():
    a = psutil.virtual_memory().available / 2**20
    if a < 230:
        raise MemoryError("停止核验，剩余内存不足 230 MiB")
    return round(a, 2)


def verify(key, file, entry):
    from transformers.models.bloom import modeling_bloom as b
    from transformers.models.llama import modeling_llama as l
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    raw = json.loads((file.parent / "config.json").read_text("utf8"))
    stem = "名单顺序是云组、山组。只采纳前者的意见。"
    prompt = stem + "云组投赞成票，山组投反对票。最终采纳的意见是"
    t = Tokenizer.from_file(str(file.parent / "tokenizer.json"))
    pids = t.encode(prompt, add_special_tokens=False).ids
    n = len(pids)
    cutoff = len(t.encode(stem, add_special_tokens=False).ids) - 1
    seqs = [
        t.encode(prompt + x, add_special_tokens=False).ids for x in ("反对", "赞成")
    ]
    assert all(x[:n] == pids for x in seqs)
    ans = next(a for a in entry["answers"] if a["row"] == "00" and a["col"] == "10")
    assert [x[n:] for x in seqs] == ans["ids"]
    del t
    gc.collect()
    # 两枚答案均为单词时只需同一条向前计算。不同长的续词在尾部补齐，前面读数不变。
    length = max(map(len, seqs)) - 1
    batch = torch.tensor([x[:-1] + [0] * (length - len(x) + 1) for x in seqs])
    if torch.equal(batch[0], batch[1]):
        batch = batch[:1]
    sz = len(batch)
    pos = torch.arange(length).expand(sz, -1)
    mask = torch.full((sz, 1, length, length), float("-inf")).triu(1)
    if key == "bloom":
        cfg = b.BloomConfig.from_dict(raw)
        assert (cfg.n_head, cfg.hidden_size) == (16, 1024)
        block = b.BloomBlock
        prefix, embed = "", "word_embeddings.weight"
        kwargs = dict(
            alibi=b.build_alibi_tensor(torch.ones_like(pos), cfg.n_head, torch.float32)
        )
    elif key == "smol":
        cfg = l.LlamaConfig.from_dict(raw)
        block = l.LlamaDecoderLayer
        prefix, embed = "model.", "model.embed_tokens.weight"
    else:
        cfg = q.Qwen3_5TextConfig.from_dict(raw.get("text_config", raw))
        prefix = "model.language_model."
        embed = prefix + "embed_tokens.weight"
        block = q.Qwen3_5DecoderLayer
    cfg._attn_implementation = "eager"

    def norm(x, name, final=False):
        with safe_open(file, framework="pt") as f:
            w = f.get_tensor(prefix + name + ".weight").float()
            if key == "bloom":
                bias = f.get_tensor(prefix + name + ".bias").float()
                return torch.nn.functional.layer_norm(
                    x, (x.shape[-1],), w, bias, cfg.layer_norm_epsilon
                )
            assert final
            typ = l.LlamaRMSNorm if key == "smol" else q.Qwen3_5RMSNorm
            ln = typ(cfg.hidden_size, eps=cfg.rms_norm_eps)
            ln.load_state_dict({"weight": w})
            return ln(x)

    with safe_open(file, framework="pt") as f:
        x = f.get_tensor(embed)[batch].float()
    if key == "bloom":
        x = norm(x, "word_embeddings_layernorm")
    elif key == "smol":
        kwargs = dict(position_embeddings=l.LlamaRotaryEmbedding(cfg)(x, pos))
    else:
        kwargs = dict(
            position_embeddings=q.Qwen3_5TextRotaryEmbedding(cfg)(
                x, pos.unsqueeze(0).expand(3, -1, -1)
            )
        )
    checks = [memory()]

    def check_norm(j):
        expected = entry["geometry"][str(j)]["prefix_norms"][0]
        observed = float(x[0, cutoff].double().norm())
        return abs(observed - expected) / expected

    delta = {0: check_norm(0)}
    for j in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = block(cfg, j).eval()
        first = prefix + ("h." if key == "bloom" else "layers.") + str(j) + "."
        with safe_open(file, framework="pt") as f:
            params = {
                name: f.get_tensor(first + name).float() for name in layer.state_dict()
            }
        layer.load_state_dict(params, strict=True, assign=True)
        checks.append(memory())
        linear = getattr(layer, "block_type", None) == "linear_attention"
        out = layer(x, attention_mask=None if linear else mask, **kwargs)
        x = out[0] if isinstance(out, tuple) else out
        if str(j + 1) in entry["geometry"]:
            delta[j + 1] = check_norm(j + 1)
        del out, params, layer
    z = norm(x[:, n - 1 :], "ln_f" if key == "bloom" else "norm", True)
    # 用库内 log_softmax 一次归一化。词表分片只减小读取时的工作集。
    parts = []
    for i in range(0, cfg.vocab_size, 4096):
        with safe_open(file, framework="pt") as f:
            w = f.get_slice(embed)[i : min(cfg.vocab_size, i + 4096)].float()
        parts.append(torch.nn.functional.linear(z, w))
        del w
    lp = torch.log_softmax(torch.cat(parts, dim=-1).double(), dim=-1)
    vals = [
        [float(lp[i % sz, j, k]) for j, k in enumerate(s[n:])]
        for i, s in enumerate(seqs)
    ]
    diff = sum(vals[1]) - sum(vals[0])
    dl = max(
        abs(u - v)
        for y, z0 in zip(vals, ans["logp"], strict=True)
        for u, v in zip(y, z0, strict=True)
    )
    return dict(
        key=key,
        logp=vals,
        difference=diff,
        max_logp_error=dl,
        same_sign=diff * ans["difference"] > 0,
        norm_relative_errors=delta,
        min_free_mib=min(checks),
    )


def main():
    if not __debug__:
        raise SystemExit("保留断言")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--save", type=Path, required=True)
    ap.add_argument("--release-import-pages", action="store_true")
    args = ap.parse_args()
    assert not args.save.exists()
    torch.set_num_threads(1)
    results = {}
    if args.release_import_pages:
        # 限此复核子进程。导入库后交还暂时不用的常驻页，不调整别的进程或系统配置。
        import ctypes
        from ctypes import wintypes

        trim = ctypes.WinDLL("psapi").EmptyWorkingSet
        trim.argtypes = [wintypes.HANDLE]
        trim.restype = wintypes.BOOL
        if not trim(wintypes.HANDLE(-1)):
            raise OSError("无法交还空闲页")
    print("Torch 已加载，剩余 MiB", memory(), flush=True)
    import transformers
    from importlib import import_module

    for mod in ("bloom", "llama", "qwen3_5"):
        import_module(f"transformers.models.{mod}.modeling_{mod}")
        if args.release_import_pages and not trim(wintypes.HANDLE(-1)):
            raise OSError("无法交还空闲页")
        print(mod, "已加载，剩余 MiB", memory(), flush=True)
    with torch.inference_mode():
        for key in ("bloom", "smol", "qwen", "dec"):
            d = json.loads((args.folder / (key + ".json")).read_text("utf8"))
            root = (
                Path.home() / ".cache/huggingface/hub"
                if key == "dec"
                else Path("D:/model/OpenO1")
            )
            path = root / d["meta"]["revision"]
            assert path.resolve().is_relative_to(root.resolve())
            (file,) = path.glob("*.safetensors")
            results[key] = verify(key, file, d)
            print(key, results[key], flush=True)
            gc.collect()
    r = dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        results=results,
        peak_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None),
    )
    with args.save.open("x", encoding="utf8", newline="\n") as f:
        json.dump(r, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    for v in results.values():
        assert v["same_sign"] and v["max_logp_error"] < 0.001
        assert max(v["norm_relative_errors"].values()) < 0.001


if __name__ == "__main__":
    main()
