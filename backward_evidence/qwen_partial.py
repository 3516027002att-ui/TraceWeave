"""Offline Qwen2.5-7B-Instruct-AWQ probe. Run qwen_ranges.py first.

Only the first 14 decoder blocks, the requested embedding rows and clause-end
residuals are used. No LM head, final RMS norm, text generation or KV cache.
The 4-bit GEMM layout follows AutoAWQ's awq/utils/packing_utils.py.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import psutil
from tokenizers import Tokenizer

import qwen_ranges as q
import scope

OUT = Path(__file__).resolve().parent
CACHE = scope.CACHE
DIM = 3584
GROUP = 128
PACK = 8
LAYERS = scope.LAYERS["qwen7"]
INVERSE = [0, 4, 1, 5, 2, 6, 3, 7]
META_PATH = OUT / "scope_qwen7_features.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    """Check source ranges and prevent wordpieces from straddling an anchor."""
    origin, header = q.header()
    man = json.loads((OUT / "qwen_blocks.json").read_text(encoding="utf8"))
    assert (man["model"], man["revision"]) == (q.MODEL, q.REV)
    assert all(sha(q.ROOT / (k + ".json")) == man[k] for k in ("tokenizer", "config"))
    assert hashlib.sha256(q.get(q.FILE, 0, 131072).read_bytes()[:origin]).hexdigest() == man["header"]
    config = json.loads((q.ROOT / "config.json").read_text(encoding="utf8"))
    quant = config["quantization_config"]
    assert (quant["bits"], quant["group_size"], quant["version"], quant["zero_point"]) == (4, GROUP, "gemm", True)
    assert config["hidden_size"] == DIM and config["num_hidden_layers"] == q.DEPTH * 2
    assert header["model.embed_tokens.weight"]["dtype"] == "F16"
    assert config["num_attention_heads"] == 28 and config["num_key_value_heads"] == 4
    assert config["hidden_act"] == "silu" and not config["use_sliding_window"]
    assert config["rope_theta"] == 1000000 and config["rms_norm_eps"] == 1e-6
    assert config["intermediate_size"] == 18944
    sources = []
    for a, b, digest in man["ranges"]:
        p = q.get(q.FILE, a, b)
        assert p.stat().st_size == b - a and sha(p) == digest
        sources.append((a, b, p))
    assert sum(b-a for a,b,p in sources) == man["bytes"]
    sources.sort()
    assert all(x[1] <= y[0] for x,y in zip(sources, sources[1:]))
    tok = Tokenizer.from_file(str(q.ROOT / "tokenizer.json"))
    rows = scope.generate()
    full = tok.encode_batch([row.text for row in rows], add_special_tokens=False)
    segments = []
    for row in rows:
        ends = [p + 1 for p in row.positions]
        segments.extend(row.text[u:v] for u, v in zip([0] + ends, ends))
    parts = tok.encode_batch(segments, add_special_tokens=False)
    primary, native, affected = [], [], []
    overlap = Counter()
    for i, (r, f) in enumerate(zip(rows, full)):
        pieces = parts[4*i:4*i+4]
        ids = [x for p in pieces for x in p.ids]
        anchors = (np.cumsum([len(p.ids) for p in pieces]) - 1).tolist()
        assert tok.decode(ids) == r.text == tok.decode(f.ids)
        assert all(tok.decode(ids[:anchor+1]) == r.text[:pos+1] for anchor,pos in zip(anchors,r.positions))
        primary.append((ids, anchors))
        if ids != f.ids:
            native_anchors = []
            for pos in r.positions:
                n = max(j for j,(a,b) in enumerate(f.offsets) if b <= pos+1)
                assert tok.decode(f.ids[:n+1]) == r.text[:f.offsets[n][1]]
                assert f.offsets[n][1] >= pos
                if f.offsets[n][1] != pos+1:
                    a, b = f.offsets[n+1]
                    assert a == pos and b > pos+1
                    overlap[r.text[a:b]] += 1
                native_anchors.append(n)
            affected.append(i)
            native.append((f.ids, native_anchors))
    assert all(rows[i].split == "scope" and rows[i].template[1] == 0 for i in affected)
    assert len(affected) == 320 and sum(overlap.values()) == 320
    examples = primary + native
    ids = sorted({v for row,_ in examples for v in row})
    emb_start, intervals = q.embedding_chunks(ids)
    downloaded = q.fetch(intervals, 4)
    assert downloaded == list(map(tuple, intervals))
    emb_sources = [(a,b,q.get(q.FILE,a,b)) for a,b in downloaded]
    emb_man = [[a,b,sha(p)] for a,b,p in emb_sources]
    emb_path = OUT / "qwen_partial_embeddings.json"
    manifest = {"model": q.MODEL, "revision":q.REV, "token_ids":ids, "ranges":emb_man}
    if emb_path.exists():
        assert json.loads(emb_path.read_text(encoding="utf8")) == manifest
    else:
        emb_path.write_text(json.dumps(manifest, indent=1)+"\n", encoding="utf8")
    embeddings = np.empty((len(ids), DIM), dtype="<f2")
    for j, idx in enumerate(ids):
        st = emb_start + idx * DIM * 2
        read_range(emb_sources, st, embeddings[j])
    lengths = np.linalg.norm(embeddings.astype("f"), axis=1)
    assert np.isfinite(embeddings).all() and lengths.min() > 0
    meta = dict(arch="qwen7", model=q.MODEL, revision=q.REV, data_hash=scope.digest(rows),
                layers=LAYERS, full_depth=config["num_hidden_layers"], depth=q.DEPTH,
                rows=len(primary), shape=[len(LAYERS),len(primary),4,DIM],
                layer_blocks_sha256_rechecked=len(sources), layer_blocks_bytes=man["bytes"],
                embeddings_sha256=sha(emb_path), embedding_rows=len(ids),
                embedding_bytes_used=embeddings.nbytes, embedding_bytes_fetched=sum(b-a for a,b in downloaded),
                embedding_norm_min=float(lengths.min()), embedding_norm_max=float(lengths.max()),
                main_tokenization="encode each of 4 clauses with final punctuation, concatenate for a single causal pass",
                main_positions=sum(len(row) for row,_ in primary),
                native_tokenization="full-text BPE, last token strictly complete at or before each punctuation, changed rows only",
                native_shape=[len(LAYERS),len(native),4,DIM], native_indices=affected,
                crossing_tokens=dict(overlap), native_extra_positions=sum(len(row) for row,_ in native))
    return meta, examples, ids, embeddings, config, (sources, origin, header)


def read_range(sources, start, arr):
    """Fill a contiguous NumPy array from the corresponding local byte ranges."""
    buf = memoryview(arr).cast("B")
    end = start + len(buf)
    pos = start
    for a, b, p in sources:
        if b <= pos:
            continue
        if a >= end:
            break
        assert a <= pos < b
        n = min(end,b) - pos
        with p.open("rb") as f:
            f.seek(pos-a)
            assert f.readinto(buf[pos-start:pos-start+n]) == n
        pos += n
        if pos == end:
            break
    assert pos == end


def read_tensor(info, name, begin=0, end=None):
    sources, origin, header = info
    m = header[name]
    shape = m["shape"]
    a, b = m["data_offsets"]
    dtype = np.dtype({"F16":"<f2", "I32":"<i4"}[m["dtype"]])
    if end is None:
        end = shape[0]
    assert 0 <= begin < end <= shape[0]
    stride = int(np.prod(shape[1:])) * dtype.itemsize
    assert shape[0] * stride == b-a
    arr = np.empty((end-begin,*shape[1:]),dtype=dtype)
    read_range(sources, origin+a+stride*begin, arr)
    if m["dtype"] == "F16":
        assert np.isfinite(arr).all()
    return arr


def unpack(x, shifts):
    return ((x[...,None] >> shifts) & 15).to(torch.int8).flatten(1)


def scalar_reference(w, z, scale, row, col):
    # Column j in an octet maps to one of 4 even lanes then 4 odd lanes.
    lane = (col % PACK) // 2 + (col % 2) * 4
    val = (int(w[row, col//PACK]) >> (4*lane)) & 15
    zero = (int(z[row//GROUP, col//PACK]) >> (4*lane)) & 15
    return np.float16((val-zero) * float(scale[row//GROUP, col]))


def dequant(info, name, device, chunk=512):
    quant = name+".qweight"
    n, packed = info[2][quant]["shape"]
    m = packed * PACK
    zs = read_tensor(info, name+".qzeros")
    ss = read_tensor(info, name+".scales")
    assert n % GROUP == 0 and zs.shape == (n//GROUP,packed) and ss.shape == (n//GROUP,m)
    assert ss.min() > 0
    shifts = torch.tensor(INVERSE, device=device, dtype=torch.int32) * 4
    scale = torch.from_numpy(ss).to(device)
    zeros = unpack(torch.from_numpy(zs).to(device), shifts)
    dst = torch.empty((m,n), device=device, dtype=torch.bfloat16)
    samples = []
    for a in range(0,n,chunk):
        b = min(n,a+chunk)
        raw = read_tensor(info,quant,a,b)
        u = unpack(torch.from_numpy(raw).to(device),shifts)
        u = u.view(-1,GROUP,m) - zeros[a//GROUP:b//GROUP,None,:]
        val = (u * scale[a//GROUP:b//GROUP,None,:]).view(b-a,m)
        dst[:,a:b].copy_(val.T)
        # Independently decode first/last rows of chunks from the packed bytes.
        if a == 0 or b == n:
            for i in (0,127,128 if b-a>128 else 64,b-a-1):
                for j in (*range(8),m//2+3,m-1):
                    ref = scalar_reference(raw,zs[a//GROUP:b//GROUP],ss[a//GROUP:b//GROUP],i,j)
                    samples.append((j,a+i,ref))
        del u, val
    rr, cc, checks = zip(*samples)
    vals = dst[list(rr),list(cc)]
    exp = torch.from_numpy(np.asarray(checks, dtype=np.float16)).to(device=device,dtype=torch.bfloat16)
    assert torch.equal(vals,exp), name
    return dst, len(checks)


def load_layer(info, layer, device):
    prefix = f"model.layers.{layer}."
    arrays = {}
    compared = 0
    for k in info[2]:
        if not k.startswith(prefix):
            continue
        key = k[len(prefix):]
        if k.endswith(".qweight"):
            values, n = dequant(info,k.removesuffix(".qweight"),device)
            arrays[key.removesuffix("qweight")+"weight"] = values
            compared += n
        elif k.endswith((".weight",".bias")):
            arrays[key] = torch.from_numpy(read_tensor(info,k)).to(device=device, dtype=torch.bfloat16)
    assert len(arrays) == 12 and compared == 560
    return arrays, compared


def apply(x, weights, freqs, reference=False):
    """Decoder block matching the Qwen2 implementation, with no padding."""
    f = torch.nn.functional
    def linear(x, key):
        return f.linear(x,weights[key+".weight"],weights.get(key+".bias"))

    def norm(x, key):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)*weights[key+".weight"]

    def rope(x):
        h, t = x.chunk(2,dim=-1)
        return x * freqs[0] + torch.cat((-t,h),dim=-1) * freqs[1]

    z = norm(x,"input_layernorm")
    keys = [linear(z,"self_attn."+p+"_proj").view(x.shape[0],x.shape[1],-1,128).transpose(1,2) for p in "qkv"]
    qv, kv, vv = keys
    qv = rope(qv)
    kv = rope(kv).repeat_interleave(7,dim=1)
    vv = vv.repeat_interleave(7,dim=1)
    if reference:
        logits = qv.float() @ kv.float().transpose(-1,-2) / (128**0.5)
        mask = torch.ones(x.shape[1],x.shape[1],device=x.device,dtype=torch.bool).triu(1)
        out = (torch.softmax(logits.masked_fill(mask,-torch.inf),dim=-1) @ vv.float()).to(x.dtype)
    else:
        out = f.scaled_dot_product_attention(qv,kv,vv, is_causal=True)
    x = x + linear(out.transpose(1,2).reshape(x.shape),"self_attn.o_proj")
    y = norm(x,"post_attention_layernorm")
    return x + linear(f.silu(linear(y,"mlp.gate_proj")) * linear(y,"mlp.up_proj"), "mlp.down_proj")


def rotations(n,device):
    inv = 1.0 / (1000000.0 ** (torch.arange(0,128,2,dtype=torch.float32,device=device)/128))
    theta = torch.outer(torch.arange(n,device=device,dtype=torch.float32),inv)
    t = torch.cat((theta,theta),dim=1)
    return t.cos().bfloat16(), t.sin().bfloat16()


def same(h, g):
    return float(torch.nn.functional.cosine_similarity(h.float(),g.float(),dim=-1).min())


def extract(inputs, batch):
    meta, examples, ids, embeddings, config, info = inputs
    torch.set_num_threads(2)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    if free < 2240*1048576 or psutil.virtual_memory().available < 1152*1048576:
        raise RuntimeError("Not enough memory to run with a desktop reserve")
    print("gpu free MiB",free//1048576,"cpu free MiB",psutil.virtual_memory().available//1048576,flush=True)
    start = time.perf_counter()
    meta.update(torch=torch.__version__, device=torch.cuda.get_device_name(),
                arithmetic="AWQ4 GEMM unpack and fp16 scale, bfloat16 residual stream, torch SDPA causal, no padding",
                batch_max=batch, attention_scaling=128**(-0.5), no_final_norm=True)
    grouped = defaultdict(list)
    for i,(tokens,_) in enumerate(examples):
        grouped[len(tokens)].append(i)
    states = []
    emb = torch.from_numpy(embeddings).to(device=device,dtype=torch.bfloat16)
    remap = {t:i for i,t in enumerate(ids)}
    for n, indices in sorted(grouped.items()):
        fr = rotations(n,device)
        for lo in range(0,len(indices),batch):
            ix = indices[lo:lo+batch]
            token_idx = torch.tensor([[remap[v] for v in examples[i][0]] for i in ix],device=device)
            anchor = torch.tensor([examples[i][1] for i in ix],device=device)
            states.append((torch.tensor(ix,device=device),emb[token_idx],anchor,fr))
    # Probe a real prefix whose continuation differs from the full text.
    check_id = len(states)//2
    cut = int(states[check_id][2][0,1]) + 1
    prefix_h = states[check_id][1][0:1,:cut].clone()
    prefix_rot = rotations(cut,device)
    meta["prefix_check_row"] = int(states[check_id][0][0])
    meta["prefix_positions"] = cut
    checkpoints = []
    m = meta["rows"]
    main_tmp = CACHE / "scope_qwen7.part.npy"
    native_tmp = CACHE / "scope_qwen7_native.part.npy"
    main = np.lib.format.open_memmap(main_tmp,mode="w+",dtype=np.float16,shape=tuple(meta["shape"]))
    native = np.lib.format.open_memmap(native_tmp,mode="w+",dtype=np.float16,shape=tuple(meta["native_shape"]))

    def write_anchors(layer):
        out = torch.empty((len(examples),4,DIM),device=device,dtype=torch.float16)
        for ii,h,pos,fr in states:
            out[ii] = h[torch.arange(len(ii),device=device)[:,None],pos].half()
        assert torch.isfinite(out).all()
        j = LAYERS.index(layer)
        for lo in range(0, len(examples), 256):
            hi = min(lo+256, len(examples))
            if lo < m:
                main[j,lo:min(hi,m)] = out[lo:min(hi,m)].cpu().numpy()
            if hi > m:
                native[j,max(lo,m)-m:hi-m] = out[max(lo,m):hi].cpu().numpy()
        main.flush()
        native.flush()
        return float(out.abs().max())

    meta["embedding_abs_max"] = write_anchors(0)
    for layer in range(q.DEPTH):
        t0 = time.perf_counter()
        weights, checked = load_layer(info,layer,device)
        param = sum(v.numel() for v in weights.values())
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        # Eager float attention control uses this block's same input.
        ref_ix = states[check_id]
        eager = apply(ref_ix[1][:1], weights, ref_ix[-1], reference=True)
        prefix_h = apply(prefix_h, weights, prefix_rot)
        for j, (ii,h,pos,fr) in enumerate(states):
            states[j] = (ii,apply(h,weights,fr),pos,fr)
        del ref_ix, weights
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        target = states[check_id][1][:1]
        eager_cos = same(target,eager)
        prefix_cos = same(target[:,:cut],prefix_h)
        assert eager_cos > .995 and prefix_cos > .98, (layer,eager_cos,prefix_cos)
        max_abs = write_anchors(layer+1) if layer+1 in LAYERS else None
        checkpoints.append(dict(layer=layer+1, params=param, scalar_checks=checked,
                          eager_min_cos=eager_cos, prefix_min_cos=prefix_cos, anchors_abs_max=max_abs,
                          weights_s=t1-t0, forward_including_checks_s=t2-t1,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,
                          ram_available_mib=psutil.virtual_memory().available//1048576))
        print("completed",layer+1,"elapsed",round(time.perf_counter()-start,2),
              "cos",round(eager_cos,6),round(prefix_cos,6),"MiB",round(torch.cuda.max_memory_allocated()/1048576),
              "RAM available",psutil.virtual_memory().available//1048576,flush=True)
    del main,native
    meta["elapsed_s"] = time.perf_counter()-start
    meta["checks"] = checkpoints
    meta["layer_params"] = sum(r["params"] for r in checkpoints)
    meta["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/1048576
    meta["peak_reserved_mib"] = torch.cuda.max_memory_reserved()/1048576
    for label, path in [("main",main_tmp), ("native",native_tmp)]:
        meta[label+"_sha256"] = sha(path)
        path.replace(path.with_name(path.name.replace(".part.npy",".npy")))
    META_PATH.write_text(json.dumps(meta,indent=1,ensure_ascii=False)+"\n", encoding="utf8")
    print("ready",meta["shape"],meta["native_shape"],"peak allocated MiB",meta["peak_allocated_mib"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extract",action="store_true",help="run 14 decoder blocks on a CUDA device")
    cli.add_argument("--batch",type=int,default=48)
    args = cli.parse_args()
    inp = prepare()
    print({k:v for k,v in inp[0].items() if k!="native_indices"},flush=True)
    if args.extract:
        import torch
        with torch.inference_mode():
            extract(inp,args.batch)
