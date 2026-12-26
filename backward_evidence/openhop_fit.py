"""Design-only model selection and fitting on a public validation split."""
import os
for t in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[t]='1'
import platform,sys,json,math,hashlib
from pathlib import Path
from collections import Counter
from time import perf_counter as now
from openhop_rank import science,network,heuristic,matrix,order,simple,locations
from openhop_light import light
from openhop_source import examples,DIGEST,split
import numpy as np
import lightgbm as gb
BASE=Path(__file__).resolve().parent
MODELS=['tiny','skim','local','undirected','directed']
N=72
OPTIONS=dict(objective='binary',learning_rate=.075,num_leaves=15,min_data_in_leaf=32,lambda_l2=3.5,
     max_bin=96,num_threads=1,force_col_wise=True,deterministic=True,seed=181302,verbosity=-1)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(file,obj):
    (BASE/file).write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def target(d,loc):
    key=[(d['context']['title'][i],j) for i,j in loc]
    wanted=set(zip(d['supporting_facts']['title'],d['supporting_facts']['sent_id']))
    ok=bool(wanted) and wanted<=set(key) and len(set(key))==len(key)
    matches=frozenset(i for i,k in enumerate(key) if k in wanted)
    return matches,ok
def model_path(m):return BASE/('openhop_'+m+'.txt')
def extract():
    starts=[0];arr={m:[] for m in MODELS}; known=[]
    proto=Counter(); mask=[];alt=[]
    for d in examples('design'):
        q=d['question']; c=d['context']
        loc=locations(c)
        gold,ok=target(d,loc)
        assert ok and len(loc)
        train=int(sha(('OpenO1 inn '+d['id']).encode())[:8],16)%5!=0
        v=science(q,c);g=network(v)
        assert loc==v['loc'] and simple(q,c)==v['tbm']
        for m in MODELS:
            x=light(c,q,m=='skim') if m in ('tiny','skim') else matrix(v,g,m)
            arr[m].append(x)
        alt.append(dict(bm25=v['tbm'],heuristic=heuristic(v,g)))
        known.extend([int(i in gold) for i in range(len(loc))])
        starts.append(len(known))
        proto.update(q=1,train=int(train),val=int(not train),gold=len(gold),sentences=len(loc))
        mask.extend([train]*len(loc))
    return starts,arr,np.asarray(known),np.asarray(mask),proto,alt
def measure(starts,output,known,mask):
    c=Counter()
    for i,(l,r) in enumerate(zip(starts,starts[1:])):
        if mask[l]:continue
        z=order(output[l:r])
        goal=known[l:r].sum()
        k=max(j+1 for j,a in enumerate(z) if known[l+a])
        c.update(n=1,k=k,sent=r-l,refs=int(goal))
        for b in [2,4,6,8,12,16]:
            c['all'+str(b)]+=int(k<=b)
            c['recall'+str(b)]+=int(sum(known[l+a] for a in z[:b]))
    return c
def fit():
    starts,arr,y,mask,report,alt=extract()
    print(report,flush=True)
    metrics={}
    for method in ('bm25','heuristic'):
        metrics[method]=measure(starts,np.asarray(sum([x[method] for x in alt],[])),y,mask)
    specs={}
    for m in MODELS:
        X=np.vstack(arr.pop(m))
        b=gb.train(OPTIONS,gb.Dataset(X[mask],label=y[mask]),num_boost_round=N)
        metrics[m]=measure(starts,b.predict(X,num_threads=1),y,mask)
        print(m,X.shape,metrics[m],flush=True)
        b=gb.train(OPTIONS,gb.Dataset(X,label=y),num_boost_round=N)
        b.save_model(str(model_path(m)))
        z=model_path(m).read_bytes()
        meta=b.dump_model()
        nodes=sum(t['num_leaves'] for t in meta['tree_info'])
        specs[m]=dict(dim=X.shape[1],sha=sha(z),bytes=len(z),leaves=nodes,thresholds=nodes-N)
    files=['openhop_source.py','openhop_rank.py','openhop_light.py','openhop_fit.py']
    save('openhop_design.json',dict(source=DIGEST,statistics=report,options=OPTIONS,n=N,
        features='Raw lexical and positional features only. No ID or official metadata as input. Training labels are public supporting_facts. Estimate on hash-held fifth of design, refit on full design.',
        versions=dict(lgb=gb.__version__,numpy=np.__version__,python=platform.python_version()),
        models=specs,check=metrics,scripts={p:sha((BASE/p).read_bytes()) for p in files}))
if __name__=='__main__':fit()
