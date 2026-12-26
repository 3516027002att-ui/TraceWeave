"""Check the custom CUDA prefix against official HF decoder blocks on CPU.

Both encodings of the first row with a punctuation boundary merge are tested.
Each linear layer is streamed in rows, decoding AWQ from raw bytes via a lookup
table, independently of the shift-and-mask implementation in qwen_partial.
"""
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
import psutil
import torch
import transformers
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Config, Qwen2DecoderLayer, Qwen2RotaryEmbedding,
)
import qwen_partial as qp


# The packed bytes encode adjacent pairs in [0,2,4,6,1,3,5,7] order.
LUT = np.asarray([(x % 16, x // 16) for x in range(256)], dtype=np.int8)


def expand(arr):
    lanes = LUT[arr.view("u1")].reshape(len(arr), -1, 2, 4)
    return lanes.swapaxes(-1,-2).reshape(len(arr), -1)


class Matrix(torch.nn.Module):
    def __init__(self, info, name, shape, bias):
        super().__init__()
        self.info = info
        self.name = name
        self.out_dim, self.in_dim = shape
        self.bias = None
        if bias:
            self.bias = torch.from_numpy(qp.read_tensor(info,name+".bias")).bfloat16()

    def forward(self, x):
        assert x.shape[-1] == self.in_dim
        out = torch.zeros(*x.shape[:-1],self.out_dim)
        zeros = expand(qp.read_tensor(self.info,self.name+".qzeros"))
        scales = torch.from_numpy(qp.read_tensor(self.info,self.name+".scales")).float()
        for a in range(0,self.in_dim,512):
            b = min(a+512,self.in_dim)
            values = expand(qp.read_tensor(self.info,self.name+".qweight",a,b))
            values = values.reshape(-1,128,self.out_dim)
            values -= zeros[a//128:b//128,None,:]
            weight = torch.from_numpy(values).float()
            weight *= scales[a//128:b//128,None,:]
            w = weight.view(b-a,-1).half().bfloat16().float()
            out += x[...,a:b].float() @ w
            del values,weight,w
        if self.bias is not None:
            out += self.bias.float()
        return out.bfloat16()


def decoder(config, layer_id, info):
    with torch.device("meta"):
        layer = Qwen2DecoderLayer(config,layer_id)
    for key, mod in list(layer.named_modules()):
        path = f"model.layers.{layer_id}.{key}"
        if isinstance(mod,torch.nn.Linear):
            layer.set_submodule(key, Matrix(info,path,mod.weight.shape,mod.bias is not None))
        if key.endswith("layernorm"):
            w = torch.from_numpy(qp.read_tensor(info,path+".weight")).bfloat16()
            mod.weight = torch.nn.Parameter(w,requires_grad=False)
    assert not any(p.is_meta for p in layer.parameters())
    return layer.eval()


@torch.inference_mode()
def verify():
    torch.set_num_threads(3)
    start = time.perf_counter()
    meta = json.loads(qp.META_PATH.read_text(encoding="utf8"))
    fresh, data, ids, table, raw_config, info = qp.prepare()
    assert all(meta[k] == v for k,v in fresh.items())
    cache = qp.CACHE / "scope_qwen7.npy"
    native = qp.CACHE / "scope_qwen7_native.npy"
    assert qp.sha(cache) == meta["main_sha256"] and qp.sha(native) == meta["native_sha256"]
    ix = meta["native_indices"][0]
    pair = [data[ix], data[meta["rows"]]]
    assert len(pair[0][0]) == len(pair[1][0])
    reference = np.stack([np.load(cache,mmap_mode="r")[:,ix], np.load(native,mmap_mode="r")[:,0]],axis=1)
    reference = torch.from_numpy(reference).float()
    token_indices = torch.tensor([[ids.index(t) for t in seq] for seq,_ in pair])
    x = torch.from_numpy(table)[token_indices].bfloat16()
    anchors = torch.tensor([p for seq,p in pair])
    n = x.shape[1]
    pos = torch.arange(n).unsqueeze(0)
    causal = torch.full((1,1,n,n),-torch.inf,dtype=torch.bfloat16).triu(1)
    cfg = Qwen2Config.from_dict(raw_config)
    cfg._attn_implementation = "sdpa"
    eager = x
    assert cfg.rope_parameters["rope_theta"] == 1e6
    rope = Qwen2RotaryEmbedding(cfg)(x,pos)
    records = []
    for block in range(qp.q.DEPTH+1):
        if block:
            mod = decoder(cfg,block-1,info)
            cfg._attn_implementation = "sdpa"
            x = mod(x,attention_mask=causal,position_embeddings=rope,position_ids=pos)
            cfg._attn_implementation = "eager"
            eager = mod(eager,attention_mask=causal,position_embeddings=rope,position_ids=pos)
            del mod
        if block in meta["layers"]:
            y = x[torch.arange(2)[:,None],anchors].float()
            ref = reference[meta["layers"].index(block)]
            score = torch.nn.functional.cosine_similarity(y,ref,dim=-1)
            baseline = eager[torch.arange(2)[:,None],anchors].float()
            original = torch.nn.functional.cosine_similarity(baseline,ref,dim=-1)
            records.append(dict(layer=block,main_cos=score[0].tolist(),native_cos=score[1].tolist(),
                           eager_main_cos=original[0].tolist(),eager_native_cos=original[1].tolist(),
                           eager_min_cos=float(original.min()),eager_pass_0_98=bool(original.min()>.98),
                           max_abs=float((y-ref).abs().max()), min_cos=float(score.min())))
            print("layer",block,"SDPA min cos",round(float(score.min()),6),"eager",round(float(original.min()),6),
                  "elapsed",round(time.perf_counter()-start,2),
                  "RAM available",psutil.virtual_memory().available//1048576,flush=True)
            if block == 0:
                assert torch.equal(y,ref)
    report = dict(model=meta["model"],revision=meta["revision"],main_row=ix,native_row=0,
                  transformers=transformers.__version__,torch=torch.__version__,
                  reference="HF Qwen2DecoderLayer CPU SDPA vs eager, byte-lookup AWQ unpack, FP32 accumulated chunked linear",
                  eager_min_cos=min(r["eager_min_cos"] for r in records),
                  eager_pass_0_98=all(r["eager_pass_0_98"] for r in records),
                  min_cos=min(r["min_cos"] for r in records),checks=records,elapsed_s=time.perf_counter()-start)
    (qp.OUT / "qwen_partial_verify.json").write_text(json.dumps(report,indent=1)+"\n",encoding="utf8")
    assert report["min_cos"] > .98


if __name__ == "__main__":
    verify()
