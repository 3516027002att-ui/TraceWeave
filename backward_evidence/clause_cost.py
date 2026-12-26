"""Local-polarity cost and failure modes. Deliberately fixed caps, no test tuning.
Question: is it cheaper to recompute role-local polarity per mention, per literal,
or per typed template? Only the last changes the learned inference function.
No independent-context assumption is made about full-sequence contextual states.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
from scope import generate,digest,OUT,CACHE
from collections import Counter,defaultdict
import numpy as np
import re,json,sys,hashlib,time,statistics
from pathlib import Path

CAP={'tiny':2,'mac':6,'dec':8}
def render(s,mode):
    if mode=='canonical':s=re.sub(r'.(?=组)','甲',s)
    return s+'。'

def parts(rows,mode):
    return [[(i//2,render(c,mode)) for i,c in enumerate(r.candidates)] for r in rows]

def setup(ds,mode):
    items=parts(ds.rows,mode)
    vocab=sorted({z for x in items for z in x})
    key={v:i for i,v in enumerate(vocab)}
    ix=np.array([[key[x] for x in sub] for sub in items],np.int32)
    return vocab,ix

def inputs(vocab,arch):
    from features import tokenizer
    tk=tokenizer(arch)
    pieces=tk.encode_batch([s for k,s in vocab],add_special_tokens=arch!='dec')
    ids=[e.ids for e in pieces]
    marks=[max(i for i,(a,b) in enumerate(e.offsets) if b==len(s)) for (_,s),e in zip(vocab,pieces)]
    for (_,s),e,p in zip(vocab,pieces,marks):
        assert e.offsets[p][1]==len(s)
    return ids,np.array(marks)

def get_batch(ids,marks,idx,torch):
    n=max(len(ids[i]) for i in idx)
    a=np.zeros((len(idx),n),dtype=np.int64)
    mask=np.zeros_like(a)
    for j,i in enumerate(idx):
        a[j,:len(ids[i])]=ids[i];mask[j,:len(ids[i])]=1
    return tuple(torch.as_tensor(z,device='cuda') for z in (a,mask,marks[idx]))
def read(base,batch,torch):
    a,mask,marks=batch
    h=base(input_ids=a,attention_mask=mask).last_hidden_state
    return h[torch.arange(len(a),device='cuda'),marks].float()
def forward(base,ids,marks,order,torch,batch_size=64,heads=None,kind=None):
    timed=0
    ans=[]
    padded=0
    for a in range(0,len(order),batch_size):
        idx=order[a:a+batch_size]
        batch=get_batch(ids,marks,idx,torch)
        padded+=batch[0].numel()
        h=read(base,batch,torch)
        if heads is not None:
            w,b=heads
            h=torch.nn.functional.normalize(h,dim=1)
            h=(h*w[kind[idx]]).sum(1)+b[kind[idx]]
        ans.append(h)
    return torch.cat(ans),padded
def first_fit(ds,hidden,ix):
    from scope_readout import fit,predict
    n=ds.train
    signs=np.empty(len(hidden),dtype=np.float64)
    heads=[]
    for group,truth in enumerate((ds.vote,ds.ruling)):
        slots=ix[:,2*group:2*group+2]
        head=fit(hidden[slots[:n]],truth[:n],n)
        idx=np.unique(slots)
        signs[idx]=predict(hidden[idx],head)
        heads.append(head)
    return signs,heads
def choice(ds,ix,scores):
    vals=scores[ix]
    raw=(vals[:,:2],vals[:,2:],np.zeros(len(vals)))
    return ds.decode(raw),ds.evaluate(raw)
def simple(x):
    return {k:x[k] for k in ('vote','ruling','answer_hits','chain_hits','strict_chain_hits',
                                'graph_hits','chain_groups_passed','groups','wrong_source_right_answer')}
def costs(ds,ix,sizes,pr,rows):
    seen={}
    for i in range(ds.train):
        for k,g in enumerate([*ds.vote[i],*ds.ruling[i]]):seen.setdefault(int(ix[i,k]),set()).add(int(g))
    certified={k:next(iter(v)) for k,v in seen.items() if len(v)==1}
    require=np.stack((pr['src'],np.full(ds.n,2),np.full(ds.n,3)),axis=1)
    result={}
    for key in ('names','paraphrase','scope'):
        ii=ds.ix[key]
        full=ix[ii].ravel()
        sub=ix[ii[:,None],require[ii]].ravel()
        cold=np.unique(full)
        cold_sub=np.unique(sub)
        # Report, separately, the cost of independent caches after having seen training forms.
        unknown=np.array([z for z in cold if z not in certified],dtype=int)
        # Covered labels must actually suffice to close the query. No inferred unknowns used.
        hits=ok=0
        for i in ii:
            a,b=ix[i,2:]
            if a not in certified or b not in certified or certified[a]==certified[b]:continue
            src=ds.join[i,certified[b]]
            v=ix[i,src]
            if v not in certified:continue
            hits+=1
            ok+=int(src==ds.source[i] and certified[v]==ds.y[i])
        # Independent worlds should not masquerade as one large reuse pool.
        per_group=[np.unique(ix[a].ravel()) for a in ii.reshape(-1,16)]
        firsts=ix[ii[::16]].ravel()
        result[key]={'rows':len(ii),'all_mentions':len(full),'all_tokens':int(sizes[full].sum()),
              'selected_mentions':len(sub),'selected_tokens':int(sizes[sub].sum()),
              'unique_global':len(cold),'unique_global_tokens':int(sizes[cold].sum()),
              'unique_selected_global':len(cold_sub),'unique_selected_global_tokens':int(sizes[cold_sub].sum()),
              'unique_per_world_sum':sum(map(len,per_group)),
              'unique_per_world_tokens':sum(int(sizes[g].sum()) for g in per_group),
              'unique_only_one_variant':len(np.unique(firsts)),'mentions_only_one_variant':len(firsts),
              'unseen_after_train':len(unknown),'unseen_tokens_after_train':int(sizes[unknown].sum()),
              'lookup_only_covered':hits,'lookup_only_correct':ok}
    return result
def model(arch,ds,mode,base,torch,timing=False):
    vocab,ix=setup(ds,mode)
    ids,marks=inputs(vocab,arch)
    sizes=np.array(list(map(len,ids)))
    order=np.arange(len(ids))
    hid,padded=forward(base,ids,marks,order,torch)
    h=hid.cpu().numpy()
    assert np.isfinite(h).all()
    scores,heads=first_fit(ds,h,ix)
    pred,ev=choice(ds,ix,scores)
    report={'head_params':int((h.shape[1]+1)*2),'vocab':len(vocab),'sizes_min_max':[int(sizes.min()),int(sizes.max())],
        'metrics':{s:simple(ds.summarize(ev,ds.ix[s])) for s in ('dev','names','paraphrase','scope')},
        'counts':costs(ds,ix,sizes,pred,ds.rows)}
    np.savez(CACHE/f'local_{arch}_{mode}.npz',scores=scores,idx=ix,
        vocabulary=np.array([s for k,s in vocab]),roles=np.array([k for k,s in vocab]),sizes=sizes,
        w=np.stack([w for w,b,n in heads]),b=np.array([b for w,b,n in heads]))
    # Cold inference-throughput control. Each mode has its own trained weights, no test labels.
    if timing:
        rep={}
        th=tuple(torch.as_tensor(z,dtype=torch.float32,device='cuda') for z in
                 (np.stack([w for w,b,n in heads]),np.array([b for w,b,n in heads])))
        roles=torch.tensor([k for k,s in vocab],device='cuda')
        ii=ds.ix['paraphrase']
        plan=ix[ii].ravel()
        unique,inv=np.unique(plan,return_inverse=True)
        # Preplanned workload: isolates model-side costs; no string parsing/tokenization in timer.
        for name,idx in [('all',plan),('distinct',unique)]:
            times=[]
            for t in range(6):
                torch.cuda.synchronize()
                start=time.perf_counter_ns()
                result,pad=forward(base,ids,marks,idx,torch,heads=th,kind=roles)
                val=result.cpu().numpy()
                flat=val if name=='all' else val[inv]
                torch.cuda.synchronize()
                if t:times.append((time.perf_counter_ns()-start)/1e6)
            got=flat.reshape(-1,4)
            actual_src=ds.join[ii,(got[:,3]>got[:,2]).astype(int)]
            actual_ans=(got[np.arange(len(ii)),actual_src]>0).astype(int)
            rep[name]={'measurements_ms':times,'median_ms':statistics.median(times),'padded':int(pad),
              'model_positions':int(sizes[idx].sum()),'calls':(len(idx)+63)//64,
              'actual_chain':int(((actual_src==ds.source[ii])&(actual_ans==ds.y[ii])).sum()),
              'agree_reference':int(((actual_src==pred['src'][ii])&(actual_ans==pred['ans'][ii])).sum()),
              'max_logit_gap':float(abs(flat-scores[plan]).max())}
            if name=='all':all_pred=(actual_src,actual_ans)
            else:rep['paired_decisions_identical']=int(((actual_src==all_pred[0])&(actual_ans==all_pred[1])).sum())
        report['timing_paraphrase']=rep
    print(arch,mode,[(s,x['chain_hits'],x['graph_hits']) for s,x in report['metrics'].items()],
          report.get('timing_paraphrase',{}).get('paired_decisions_identical'),flush=True)
    return report

def run():
    from scope_readout import Data
    from features import torch,load,transformers
    import gc
    torch.set_num_threads(2)
    transformers.logging.set_verbosity_error()
    ds=Data()
    file=OUT/'clause_results.json'
    result={'data_hash':digest(ds.rows),'program_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'method':'each clause with terminator 。 alone, final punctuation vector, L2, ridge alpha=1. Roles from punctuation and order, bindings from names. Exact cache has original name. Canonical cache replaces subject by 甲 before training and inference. No final conclusion sharing.',
            'known_limits':'two complementary votes and rulings, controlled reassignment, no real semantic certification. Train lookup is purely empirical and abstains on unknown templates.',
            'timing':'MacBERT layer 6, GPU and input assembly with padding, data transfer, FP32 head, copy back, inverse map. 1 warmup 5 replicates batch 64. Excludes tokenizer and key planning. Uses 1024 matched paraphrase rows, not a natural query rate.',
            'layers':CAP}
    if len(sys.argv)>1 and file.is_file():
        old=json.loads(file.read_text(encoding='utf8'))
        if old['program_hash']==result['program_hash'] and old['data_hash']==result['data_hash']:result=old
    with torch.inference_mode():
        for arch in sys.argv[1:] or CAP:
            base,mods=load(arch,cut=CAP[arch])
            torch.cuda.reset_peak_memory_stats()
            result[arch]={mode:model(arch,ds,mode,base,torch,arch=='mac') for mode in ('literal','canonical')}
            result[arch]['peak_allocated_mib']=torch.cuda.max_memory_allocated()/1048576
            file.write_text(json.dumps(result,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
            del base,mods
            gc.collect()
            torch.cuda.empty_cache()
if __name__=='__main__':run()
