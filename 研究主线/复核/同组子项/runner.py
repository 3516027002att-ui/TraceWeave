"""Whole-document native-token passes. No query, forced answer or task labels."""
from pathlib import Path
import sys,os,time,argparse,hashlib,json
from collections import Counter
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import numpy as np,psutil
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
import four_readers as base
INHASH='e0eae363b0f08e9645cd1909f4e031b37183fd12c7f88585bb6737cb597977ba'
CORE='7ec0ddc444a6e9e0ad783b55a4ff33bcb0d1dbbe12409b33c75efc2b8a6193e3'
def sha(p):
    with Path(p).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def folder(k):
    return (Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1'))/base.FOLDERS[k]
def guard(limit,history):
    for _ in range(51):
        free=psutil.virtual_memory().available/2**20
        pm=psutil.Process().memory_info();peak=getattr(pm,'peak_wset',pm.rss)/2**20
        if peak>800:raise MemoryError(peak)
        if free>=limit:
            history.append((free,peak));return
        time.sleep(5)
    raise MemoryError(free)
class Line:
    def __init__(self,data,tk,dry):
        x=data['text'];o=tk.encode(x,add_special_tokens=False)
        assert tk.decode(o.ids,skip_special_tokens=False)==x
        n=len(o.ids);assert 0<n<=3450
        self.ids=np.asarray(o.ids,dtype=np.int64)
        self.pos=np.arange(n);self.parent=self.pos-1;self.uses=Counter(self.parent)
        if not dry:self.forbidden=np.triu(np.ones((n,n),dtype=bool),k=1)
        self.refs=[]
        for j,a,b in data['spans']:
            inds=[i for i,(u,v) in enumerate(o.offsets) if v>a and u<b]
            assert inds and inds==list(range(inds[0],inds[-1]+1))
            u,v=o.offsets[inds[0]][0],o.offsets[inds[-1]][1]
            assert 0<inds[0] and u<=a and v>=b
            self.refs.append([j,a,b,inds[0],inds[-1]+1,u,v])
        self.obs=sorted(set(i for j,a,b,l,r,u,v in self.refs for i in range(l,r)))
        assert len(self.obs) and len(self.obs)<400
        self.targets={i-1:j for j,i in enumerate(self.obs)}
def score(w,t,h):
    # Each state predicts only its actual next text token. Stream vocabulary blocks.
    ans=t.ids[t.obs];raw=np.full(len(ans),np.nan);z=np.full(len(ans),-np.inf)
    for i in range(0,w.vocab,1024):
        weight=w(w.embed,i,min(1024,w.vocab-i));logits=(h@weight.T).astype('f8')
        rows=np.flatnonzero((ans>=i)&(ans<i+len(weight)))
        raw[rows]=logits[rows,ans[rows]-i]
        m=logits.max(axis=1)
        z=np.logaddexp(z,m+np.log(np.exp(logits-m[:,None]).sum(axis=1)))
    assert np.isfinite(raw-z).all() and np.max(raw-z)<1.e-6
    return (raw-z).tolist()
def run(k,dry,only):
    assert __debug__ and sha(base.__file__)==CORE and sha(HERE/'inputs.json')==INHASH
    docs=json.loads((HERE/'inputs.json').read_bytes());assert len(docs)==45
    path=folder(k);guard(2300,[])
    tokenizer=Tokenizer.from_file(str(path/'tokenizer.json'))
    config=json.loads((path/'config.json').read_bytes())
    layers=[0,1,16,32] if k=='smol' else [0,1,12,24]
    if not dry:
        [model]=list(path.glob('*.safetensors'));assert sha(model)==base.HASH[k]
        (HERE/k).mkdir(exist_ok=True)
    width=[]
    for g,record in docs.items():
        if only and g not in only:continue
        st=time.perf_counter();hist=[]
        guard(2150,hist);line=Line(record,tokenizer,dry)
        width.append((len(line.ids),len(line.obs)))
        if dry:continue
        p=HERE/k/g;out=p.with_suffix('.npz')
        assert not out.exists() and not p.with_suffix('.json').exists()
        def check():guard(1750,hist)
        val={}
        def capture(t,x):
            a=layers[len(val)];val[str(a)]=x[t.obs].copy()
            check()
            return a
        base.geometry=capture;base.scores=score
        with model.open('rb') as stream:
            weights=base.Weights(stream,k)
            _,lp=base.run_model(weights,line,k,config,check)
        check()
        assert list(val)==list(map(str,layers)) and len(lp)==len(line.obs)
        with out.open('xb') as f:np.savez(f,**val)
        info=dict(key=k,g=g,core=CORE,input=INHASH,script=sha(__file__),revision=base.FOLDERS[k],
          tokenizer=sha(path/'tokenizer.json'),config=sha(path/'config.json'),weight=base.HASH[k],
          arrays=sha(out),weight_bytes=weights.count,count=len(line.ids),obs=line.obs,
          ids=line.ids[line.obs].tolist(),refs=line.refs,lp=lp,layers=layers,
          seconds=time.perf_counter()-st,min_free=min(a for a,b in hist),peak=max(b for a,b in hist))
        with p.with_suffix('.json').open('x',encoding='utf8') as f:json.dump(info,f,allow_nan=False)
        print('ok',k,g,len(lp),round(info['min_free']),round(info['peak']),round(info['seconds'],1),flush=True)
        del line,val
    if dry:print(k,len(width),max(a for a,b in width),max(b for a,b in width),sum(a for a,b in width),sum(b for a,b in width))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('key',choices=base.FOLDERS);p.add_argument('--dry',action='store_true')
    p.add_argument('--only',nargs='+',choices=[f'{a:03}' for a in range(45)])
    a=p.parse_args();run(a.key,a.dry,a.only)
