"""Read only candidate sentence ends and two query anchors from local frozen encoders.
Residuals are sampled AFTER each block, BEFORE any final stack normalization.
Cached .npy files are experiment scratch data, not required for reading the results.
"""
from __future__ import annotations
import argparse, gc, json, time, platform, tempfile
from pathlib import Path
import numpy as np
import torch
import transformers
from tokenizers import Tokenizer
from worlds import generate,digest
import probe
from tiny_setup import ROOT as TINY
OUT=Path(__file__).resolve().parent
CACHE=Path(tempfile.gettempdir())/'openo1-evidence-181217'
MBC='a986e004d2a7f2a1c2f5a3edef4e20604a974ed1'
SOURCES={'tiny':TINY,'mac':Path.home()/'.cache/huggingface/hub/models--hfl--chinese-macbert-base/snapshots'/MBC,
         'dec':probe.DEFAULT}
LAYERS={'tiny':[0,1,2],'mac':[0,1,2,3,4,6,8,10,12], 'dec':[0,1,2,4,8,12,16,20,24]}
def tokenizer(arch):
    if arch=='tiny':
        from tokenizers import BertWordPieceTokenizer
        return BertWordPieceTokenizer(str(TINY/'vocab.txt'))
    return Tokenizer.from_file(str(SOURCES[arch]/'tokenizer.json'))

def load(arch,cut=None,device='cuda'):
    kw=dict(local_files_only=True,trust_remote_code=False,weights_only=True)
    if arch!='dec':
        base=transformers.AutoModel.from_pretrained(SOURCES[arch],add_pooling_layer=False,**kw)
        if cut is not None:
            base.encoder.layer=base.encoder.layer[:cut]
        blocks=base.encoder.layer
        emb=base.embeddings
    else:
        model=transformers.AutoModelForCausalLM.from_pretrained(SOURCES[arch],use_safetensors=True,dtype=torch.bfloat16,**kw)
        base=model.model
        if cut is not None:
            base.layers=base.layers[:cut]
        base.norm=torch.nn.Identity()
        blocks,emb=base.layers,base.embed_tokens
        base.config.use_cache=False
        del model
    base.requires_grad_(False).eval()
    base.to(device=device,dtype=torch.bfloat16)
    return base,[emb]+list(blocks)

def encode(tok,arch,rows):
    encs=tok.encode_batch([c.text for c in rows],add_special_tokens=arch!='dec')
    out=[]
    for r,e in zip(rows,encs):
        idx={end-1:i for i,(begin,end) in enumerate(e.offsets) if end>begin}
        def token_at(pos):
            # Rightmost subpiece covering a character. Refuse cross-sentence anchor merges.
            if pos in idx:return idx[pos]
            return max(i for i,(a,b) in enumerate(e.offsets) if a<=pos<b)
        p=[token_at(i) for i in r.stops]+[token_at(r.qstart),token_at(r.qend)]
        assert len(set(p))==len(p)
        assert all(e.offsets[j][1]==i+1 for i,j in zip(r.stops,p))
        assert len(e.ids)<=512
        out.append((e.ids,p))
    return out

def collate(encs,indices,max_terms,device='cuda'):
    size=max(len(encs[i][0]) for i in indices)
    x=np.zeros((len(indices),size),dtype=np.int64)
    mask=np.zeros_like(x)
    p=np.zeros((len(indices),max_terms+2),dtype=np.int64)
    for row,i in enumerate(indices):
        ids,anchors=encs[i]
        x[row,:len(ids)]=ids
        mask[row,:len(ids)]=1
        p[row,:len(anchors)-2]=anchors[:-2]
        p[row,-2:]=anchors[-2:]
    return tuple(torch.as_tensor(a,device=device) for a in (x,mask,p))

def run_anchors(base,modules,layers,batch):
    x,mask,p=batch
    positions=torch.arange(x.shape[0],device=x.device)[:,None]
    captures={}
    def capture(i):
        def hook(mod,inp,out):
            y=out[0] if isinstance(out,tuple) else out
            captures[i]=y[positions,p]
        return hook
    handles=[modules[l].register_forward_hook(capture(l)) for l in layers]
    try:
        base(input_ids=x,attention_mask=mask)
    finally:
        for h in handles:h.remove()
    return torch.stack([captures[l] for l in layers])

@torch.inference_mode()
def extract(arch,batch,cache=CACHE):
    rows=generate()
    cache.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    transformers.logging.set_verbosity_error()
    device='cuda'
    L=LAYERS[arch]
    encs=encode(tokenizer(arch),arch,rows)
    order=sorted(range(len(rows)),key=lambda i:len(encs[i][0]))
    max_terms=max(len(c.stops) for c in rows)
    print('Loading',arch,'tokens',len(encs[order[0]][0]),len(encs[order[-1]][0]),flush=True)
    base,modules=load(arch)
    assert L[-1]==len(modules)-1
    dim=base.config.hidden_size
    arr=np.lib.format.open_memmap(cache/f'{arch}.npy',mode='w+',dtype=np.float16,shape=(len(L),len(rows),max_terms+2,dim))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter()
    for n in range(0,len(rows),batch):
        ii=order[n:n+batch]
        b=collate(encs,ii,max_terms)
        hidden=run_anchors(base,modules,L,b).float()
        assert torch.isfinite(hidden).all()
        arr[:,ii]=hidden.half().cpu().numpy()
        if n==0 or (n//batch)%20==0:
            print(arch,n,len(rows),round(time.perf_counter()-begin,2),flush=True)
    elapsed=time.perf_counter()-begin
    # Re-evaluate an unpadded singleton. Record small bfloat16 / kernel differences.
    comparisons=[]
    for i in (order[8],order[-1]):
        b=collate(encs,[i],max_terms)
        h=run_anchors(base,modules,L,b).float()[:,0]
        old=torch.tensor(arr[:,i],device=device).float()
        cos=torch.nn.functional.cosine_similarity(h,old,dim=-1)
        comparisons.append({'row':i,'min_cos':float(cos.min()),'mean_cos':float(cos.mean())})
    meta={'arch':arch,'snapshot':SOURCES[arch].name,'torch':torch.__version__,'transformers':transformers.__version__,
      'python':platform.python_version(),'gpu':torch.cuda.get_device_name(),'device':device,'dtype':'bfloat16',
      'layers':L,'dim':dim,'rows':len(rows),'data_hash':digest(rows),'shape':arr.shape,
      'mean_tokens':float(np.mean([len(e[0]) for e in encs])),'max_tokens':max(len(e[0]) for e in encs),
      'elapsed_s':elapsed,'batch':batch,'peak_mib':torch.cuda.max_memory_allocated()/1048576,
      'params':sum(p.numel() for p in base.parameters()),'padding_check':comparisons,
      'params_through_layer':{str(i):sum(p.numel() for m in modules[:i+1] for p in m.parameters()) for i in L}}
    arr.flush()
    (OUT/f'{arch}_features.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(meta),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arch',choices=['tiny','mac','dec','both','all'])
    parser.add_argument('--batch',type=int,default=12)
    args=parser.parse_args()
    for arch in (list(LAYERS) if args.arch=='all' else ['mac','dec'] if args.arch=='both' else [args.arch]):
        extract(arch,args.batch)
        gc.collect()
        torch.cuda.empty_cache()
