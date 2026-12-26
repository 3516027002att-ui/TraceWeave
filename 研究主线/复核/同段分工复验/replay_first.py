"""Replay one sealed Qwen batch and two isolated equal rows. Capture line-level equal-input traces."""
from pathlib import Path
import sys, inspect, json, linecache
import runner as r
import numpy as np

f=r.base
M=np.load("frozen.npz")
layout=json.loads(Path("layout.json").read_bytes())
items=[(r.Entry(M["tokens"][l:h]),i) for l,h,i in layout]
ref=M["first"]
weights={k:M[k] for k in M.files if "." in k}
calls={}


def run(which, entries, src):
    tree=r.build_batch_tree(entries)
    assert len(src)==len(tree.ids)
    L,R=[slice(a,b)for a,b,j in tree.ranges if j in (572,574)]
    assert np.array_equal(tree.ids[L],tree.ids[R]) and np.array_equal(src[L],src[R])
    assert np.array_equal(tree.pos[L],tree.pos[R])
    assert tree.parent[L.start]==tree.parent[R.start]==-1
    assert np.array_equal(tree.parent[L][1:]-L.start,tree.parent[R][1:]-R.start)
    stages=[]
    sig=[]
    last={}
    functions={t.__code__ for t in (f.gated,f.decoder_block,f.rms,f.sigmoid)}
    def add(x,loc):
        if not isinstance(x,np.ndarray) or not x.ndim or len(x)!=len(src):return
        if x.dtype!=np.float32:return
        a=x[L];b=x[R]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError(loc)
        delta=np.abs(a-b)
        stages.append([loc,int(np.count_nonzero(delta)),float(delta.max(initial=0)),
                       [int(np.count_nonzero(t)) for t in delta]])
    def trace(frame,event,result):
        if frame.f_code not in functions:return None
        fn=frame.f_code.co_name
        key=id(frame)
        if event=="call":
            last[key]=None
            if fn in ("sigmoid","rms"):
                add(frame.f_locals["x"],fn+"_input")
            return trace
        if event=="return":
            add(result,fn+"_output")
            if fn=="sigmoid":
                x=frame.f_locals["x"]
                addr=np.argwhere((result[L]!=result[R])&(x[L]==x[R]))
                if len(addr):
                    i=tuple(addr[0])
                    one=x[L][i].item()
                    a1=f.sigmoid(np.array([one],dtype="f4"))[0].item()
                    a2=f.sigmoid(np.array([one],dtype="f4"))[0].item()
                    sig.append(dict(shape=list(x.shape),input=one,values=[float(result[L][i]),float(result[R][i])],
                                    separate=[a1,a2],matches=int(len(addr))))
            last.pop(key,None)
            return trace
        if fn not in ("decoder_block","gated") or event!="line":return trace
        line=frame.f_lineno
        prev=last[key]
        last[key]=line
        if prev is None:return trace
        code=linecache.getline(frame.f_code.co_filename,prev).strip()
        if code.startswith("for i, prev"):return trace
        if fn=="gated" and "i" in frame.f_locals and frame.f_locals["i"]<len(src)-1:return trace
        for name in ("x","y","z","mix","s","q","k","v","beta","a","decay","u"):
            if name=="y" and fn=="gated" and line<=f.gated.__code__.co_firstlineno+33:continue
            if name in frame.f_locals and (name in code.partition("=")[0] or code.startswith("z = x @")):
                add(frame.f_locals[name],f"{fn}:{prev}:{name}")
        return trace
    sys.settrace(trace)
    try:
        y=f.decoder_block(tree,src,weights.__getitem__,True,True,1e-6)
    finally:
        sys.settrace(None)
    add(y,"final")
    np.save(which+".npy",y,allow_pickle=False)
    calls[which]=dict(stages=stages,sigmoid_witness=sig,start=[L.start,R.start],shape=list(src.shape),
                      equal_tokens=len(tree.ids[L]),differing=[s for s in stages if s[1]][:4])
    return y


if __name__=="__main__":
    assert __debug__ and not Path("trace.json").exists()
    src=M["emb"]
    full=run("batch",items,src)
    calls["batch"]["repeat_max"]=float(np.abs(full-ref).max())
    calls["batch"]["exact"]=bool(full.tobytes()==ref.tobytes())
    subset=[(t,i) for t,i in items if i in (572,574)]
    ids=[slice(l,h)for l,h,i in layout if i in (572,574)]
    small=run("pair",subset,np.vstack([src[t] for t in ids]))
    calls["pair"]["vs_full"]=[float(np.abs(small[i*7:i*7+7]-full[t]).max())for i,t in enumerate(ids)]
    with Path("trace.json").open("x",encoding="utf8")as out:
        json.dump(calls,out,indent=1,allow_nan=False)
    assert calls["batch"]["exact"]
