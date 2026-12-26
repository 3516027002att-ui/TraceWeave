"""Official GPU decoder cross-check with the original same-length minibatches.

Compares official Qwen2DecoderLayer using SDPA and eager attention against
the stored anchors of the custom forward, with a common per-layer input as
an additional control. Identical weights and data, no KV or generation.
"""
from collections import defaultdict
import json
import time
from unittest.mock import patch
import psutil
import numpy as np
import torch
import transformers
from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2DecoderLayer, Qwen2RotaryEmbedding
import qwen_partial as qp


def stat(a,b):
    assert a.shape==b.shape
    d = (a.float()-b.float()).abs()
    c = torch.nn.functional.cosine_similarity(a.float(),b.float(),dim=-1)
    return dict(min_cos=float(c.min()),mean_cos=float(c.mean()),max_abs=float(d.max()),
                mismatches=int((d>0).sum()),count=d.numel())


@torch.inference_mode()
def verify():
    start = time.perf_counter()
    torch.set_num_threads(2)
    qp.torch = torch
    device = torch.device("cuda")
    meta = json.loads(qp.META_PATH.read_text(encoding="utf8"))
    fresh, data, ids, table, raw_config, info = qp.prepare()
    assert all(meta[k]==v for k,v in fresh.items())
    cache, native = qp.CACHE / "scope_qwen7.npy", qp.CACHE / "scope_qwen7_native.npy"
    assert qp.sha(cache) == meta["main_sha256"] and qp.sha(native) == meta["native_sha256"]
    assert torch.cuda.mem_get_info()[0] > 1200*1048576
    assert psutil.virtual_memory().available > 1300*1048576
    grouped = defaultdict(list)
    for i,(tokens,_) in enumerate(data):
        grouped[len(tokens)].append(i)
    samples = [0,meta["prefix_check_row"],meta["native_indices"][0],meta["rows"]]
    selected = []
    for ix in samples:
        group = grouped[len(data[ix][0])]
        first = group.index(ix)//meta["batch_max"] * meta["batch_max"]
        selected.append(group[first:first+meta["batch_max"]])
    assert len(set(tuple(x) for x in selected)) == len(selected)
    main_ref = np.load(cache,mmap_mode="r")
    native_ref = np.load(native,mmap_mode="r")
    cfg = Qwen2Config.from_dict(raw_config)
    cfg._attn_implementation="sdpa"
    assert cfg.rope_parameters["rope_theta"] == 1e6
    rotary = Qwen2RotaryEmbedding(cfg).to(device)
    inputs = []
    for indices in selected:
        token_indices = torch.tensor([[ids.index(t) for t in data[i][0]] for i in indices])
        x = torch.from_numpy(table)[token_indices].to(device=device,dtype=torch.bfloat16)
        p = torch.tensor([data[i][1] for i in indices],device=device)
        n = x.shape[1]
        pos = torch.arange(n,device=device).unsqueeze(0)
        causal = torch.full((1,1,n,n),-torch.inf,dtype=torch.bfloat16,device=device).triu(1)
        rope = rotary(x,pos)
        assert all(torch.equal(a[0],b) for a,b in zip(rope,qp.rotations(n,device)))
        reference = torch.from_numpy(np.stack([main_ref[:,i] if i < meta["rows"] else
                           native_ref[:,i-meta["rows"]] for i in indices],axis=1)).to(device)
        inputs.append(dict(sdpa=x,eager=x,custom=x,explicit=x,anchors=p,ref=reference,mask=causal,pos=pos,rope=rope))
    del main_ref,native_ref
    logs = []
    for number in range(1,qp.q.DEPTH+1):
        k = number-1
        with torch.device("meta"):
            decoder = Qwen2DecoderLayer(cfg,k)
        params, count = qp.load_layer(info,k,device)
        decoder.load_state_dict(params,strict=True,assign=True)
        decoder.eval()
        results = []
        for batch in inputs:
            old = batch["sdpa"]
            cfg._attn_implementation="sdpa"
            batch["sdpa"] = decoder(old,position_embeddings=batch["rope"],position_ids=batch["pos"])
            # Pin the backend to HF's explicit key/value repetition path. Its
            # default value with this CUDA device is GQA within the SDPA kernel.
            with patch("transformers.integrations.sdpa_attention.use_gqa_in_sdpa",return_value=False):
                batch["explicit"] = decoder(batch["explicit"],position_embeddings=batch["rope"],
                                            position_ids=batch["pos"])
            batch["custom"] = qp.apply(batch["custom"],params,batch["rope"])
            cfg._attn_implementation="eager"
            batch["eager"] = decoder(batch["eager"],attention_mask=batch["mask"],
                                     position_embeddings=batch["rope"],position_ids=batch["pos"])
            same_in = decoder(old,attention_mask=batch["mask"],position_embeddings=batch["rope"],
                              position_ids=batch["pos"])
            result = dict(sdpa_custom=stat(batch["sdpa"],batch["custom"]),
                          explicit_custom=stat(batch["explicit"],batch["custom"]),
                          sdpa_eager_same_input=stat(batch["sdpa"],same_in),
                          sdpa_eager_cumulative=stat(batch["sdpa"],batch["eager"]))
            if number in meta["layers"]:
                row = torch.arange(len(batch["sdpa"]),device=device)[:,None]
                for method in ["sdpa","eager","custom","explicit"]:
                    result[method+"_cache"] = stat(batch[method][row,batch["anchors"]],
                                    batch["ref"][meta["layers"].index(number)])
            results.append(result)
        del params,decoder
        print("block",number,"custom-vs-HF",min(r["sdpa_custom"]["min_cos"] for r in results),
              "explicit-KV vs custom",max(r["explicit_custom"]["max_abs"] for r in results),
              "HF-vs-cache",min(r["sdpa_cache"]["min_cos"] for r in results) if number in meta["layers"] else None,
              "eager-vs-SDPA",min(r["sdpa_eager_cumulative"]["min_cos"] for r in results),
              "ram free MiB",psutil.virtual_memory().available//1048576,flush=True)
        logs.append(dict(block=number,batches=results))
    summary = {}
    for key in logs[-1]["batches"][0]:
        all_results = [b[key] for line in logs for b in line["batches"] if key in b]
        summary[key] = dict(min_cos=min(r["min_cos"] for r in all_results),
                  max_abs=max(r["max_abs"] for r in all_results),
                  mismatches=sum(r["mismatches"] for r in all_results),count=sum(r["count"] for r in all_results))
    report = dict(model=meta["model"],revision=meta["revision"],special_rows=samples,batches=selected,
                  transformers=transformers.__version__,torch=torch.__version__,
                  reference="official Qwen2DecoderLayer CUDA, shared AWQ weights, HF SDPA vs HF eager and custom",
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,
                  summary=summary,checks=logs,elapsed_s=time.perf_counter()-start)
    print(summary,flush=True)
    (qp.OUT / "qwen_partial_hf.json").write_text(json.dumps(report,indent=1)+"\n",encoding="utf8")
    # The default GQA path is a sensitivity control, not a bitwise reference.
    assert summary["sdpa_cache"]["min_cos"]>.999
    assert summary["explicit_custom"]["mismatches"] == 0 and summary["explicit_cache"]["mismatches"] == 0


if __name__=="__main__":
    verify()
