"""Verify frozen paired language readings, with cross-wording linear directions."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import json, argparse, re, numpy as np
from pathlib import Path
from make import HEAD,FILL,QUESTIONS,build,HERE
from runner import Tree,folder,sha,base,Tokenizer
EPS=1.e-4
def read(p):return json.loads(p.read_bytes())
def verify(name):
    for f,h in read(HERE/name)['files'].items():assert sha(HERE/f)==h,f
def direction(t,p,n):
    yes=bool(re.search(r'\b(?:'+p+r')\b',t));no=bool(re.search(r'\b(?:'+n+r')\b',t))
    assert yes!=no
    return 1 if yes else -1
def parse(row):
    text=row['body'];assert text.startswith(HEAD)
    t=text[len(HEAD):];f=int(t.startswith(FILL))
    t=t.removeprefix(FILL).lower()
    w=1 if t.startswith('compared with') else 2 if t.startswith('the ') else 3 if t.startswith('relative to') else 0
    d=direction(t,'increased|rise','decreased|fall')
    m=direction(t,'more|larger','less|smaller')
    s=direction(t,'exports','imports')
    r=direction(t,'previous estimate|earlier estimate|first estimate','previous quarter|prior quarter|last quarter')
    assert len(QUESTIONS)==len(row['prompts'])==8 and all(prompt==text+'\n'+q+' Answer Yes or No.\nAnswer:' for prompt,q in zip(row['prompts'],QUESTIONS))
    return (w,f,r,s,d,m),(d,r,d*m,d*m*s)
def data():
    verify('运行前.json')
    assert build()==(HERE/'inputs.json').read_bytes()
    rows=read(HERE/'inputs.json');x,y=map(np.array,zip(*(parse(r) for r in rows)))
    assert len(set(map(tuple,x)))==len(x)==128
    for w in range(4):
        for f in range(2):
            assert np.array_equal(x[(x[:,0]==w)&(x[:,1]==f),2:],x[:16,2:])
    return rows,x,y
def load(k,rows):
    root=HERE/'执行'/k;path=folder(k)
    tok=Tokenizer.from_file(str(path/'tokenizer.json'))
    en=lambda s:tok.encode(s,add_special_tokens=False).ids
    expected=dict(key=k,revision=base.FOLDERS[k],weight=base.HASH[k],script=sha(HERE/'runner.py'),
            input=sha(HERE/'inputs.json'),core=sha(HERE.parent/'four_readers.py'),
            tokenizer=sha(path/'tokenizer.json'),config=sha(path/'config.json'))
    assert len(list(root.glob('*.json')))==len(list(root.glob('*.npz')))==32
    layers=[0,1,16,32] if k=='smol' else [0,1,12,24]
    diag={str(l):[] for l in layers};answer=[];info=[]
    for g in range(32):
        p=root/f'{g:03}';obj=read(p.with_suffix('.json'));m=obj['meta']
        assert all(m[t]==v for t,v in expected.items())
        assert m['g']==p.name and m['arrays']==sha(p.with_suffix('.npz'))
        part=rows[4*g:4*g+4];tr=Tree(tok,part,k)
        assert m['obs']==tr.observe and m['output_ids']==tr.ids[tr.observe].tolist()
        assert m['output_pos']==tr.pos[tr.observe].tolist()
        assert m['count']==len(tr.ids) and m['positions']==len(tr.targets)==32
        assert m['layers']==layers and m['available']>=1600 and m['peak']<=550*2**20
        assert len(obj['answers'])==32 and m['raw']==sum(z['length'] for z in obj['answers'])
        for j,v in enumerate(obj['answers']):
            r=part[j//8];q=r['prompts'][j%8];ids=en(q)
            assert tok.decode(ids,skip_special_tokens=False)==q
            assert v['row']==r['id'] and v['col']==j%8 and v['length']==len(ids)
            for w,tail,logp in zip((' No',' Yes'),v['ids'],v['logp'],strict=True):
                assert en(q+w)==ids+tail
                assert len(tail)==len(logp)>0 and all(np.isfinite(x) and x<=0 for x in logp)
            d=sum(v['logp'][1])-sum(v['logp'][0]);assert v['difference']==d
            answer.append(d)
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as pack:
            assert pack.files==list(diag)
            for l in diag:
                v=pack[l];assert list(v.shape)==m['shape'] and v.dtype==np.float32 and np.isfinite(v).all()
                assert v.shape==(36,960 if k=='smol' else 1024)
                diag[l].append(v.reshape(4,9,-1))
        info.append({t:m[t] for t in ['available','peak','weight_bytes','raw','count','seconds']})
    return np.asarray(answer).reshape(128,4,2),{l:np.concatenate(t).astype(float) for l,t in diag.items()},info
def direct(a,y):
    gold=y[:,:,None]*np.array([1.,-1.])[None,None,:]
    d=a*gold>EPS
    return dict(hit=int(d.sum()),full=int(d.all(axis=(1,2)).sum()),per_item=d.sum(axis=(0,2)).tolist(),
        yes=int((a>EPS).sum()),both=d.all(axis=2).sum(axis=0).tolist(),
        complete_test=int(d[32:].all(axis=(1,2)).sum()),undecided=int((abs(a)<=EPS).sum()))
def fit(t,y):
    if t.ndim==2:t=np.repeat(t[:,None,:],4,axis=1)
    z=t[:16];a=y[:16]
    assert np.all(a.sum(axis=0)==0)
    direction=(a[...,None]*z).sum(axis=0)/8
    mean=z.mean(axis=0)
    for i in range(4):
        assert np.allclose(direction[i],z[a[:,i]==1,i].mean(axis=0)-z[a[:,i]==-1,i].mean(axis=0))
    norm=(direction**2).sum(axis=1)
    proj=((t-mean)*direction).sum(axis=2)
    return np.divide(proj,norm,out=np.zeros_like(proj),where=norm>1.e-12),norm
def grade(h,x,y):
    assert h.shape==y.shape==(128,4)
    ok=(h*y>EPS)
    assert np.array_equal(x[:,0],np.repeat(np.arange(4),32)) and np.array_equal(x[:,1],np.tile(np.repeat([0,1],16),4))
    stable=ok.reshape(4,2,16,4);test=stable[1:]
    out=dict(hit=ok.sum(axis=0).tolist(),complete=int(ok.all(axis=1).sum()),stable=stable.all(axis=(0,1)).sum(axis=0).tolist(),
       stable_all=int(stable.all(axis=(0,1,3)).sum()),test=test.sum(axis=(0,1,2)).tolist(),test_all=int(test.all(axis=3).sum()),
       stable_test=test.all(axis=(0,1)).sum(axis=0).tolist(),stable_test_all=int(test.all(axis=(0,1,3)).sum()),
       per_form=stable.sum(axis=(1,2)).tolist(),both_refs=[ok[x[:,2]==r].sum(axis=0).tolist() for r in (1,-1)],
       missing=(abs(h)<=EPS).sum(axis=0).tolist(),field={},score=h.tolist())
    index={tuple(v):i for i,v in enumerate(x)}
    for col,what in enumerate(('r','s','d','m'),2):
        u=np.where(x[:,col]==1)[0];v=x[u].copy();v[:,col]=-1
        v=np.array([index[tuple(i)] for i in v])
        assert v.shape==(64,)
        flip=y[u]!=y[v]
        assert (flip==flip[:1]).all()
        need=(ok[u]&ok[v])[:,flip[0]].all(axis=1)
        keep=(ok[u]&ok[v])[:,~flip[0]].all(axis=1)
        res={}
        for name,g in [('affected',need),('unchanged',keep),('together',need&keep)]:
            t=g.reshape(4,2,8)
            res[name]=dict(count=int(g.sum()),test=int(t[1:].sum()),stable=int(t.all(axis=(0,1)).sum()),
                stable_test=int(t[1:].all(axis=(0,1)).sum()),both_prefix=int(t.all(axis=1).sum()),per_form=t.sum(axis=(1,2)).tolist())
        out['field'][what]=res
    return out
def main():
    rows,x,y=data();verify('执行封存.json')
    out={};baseline={'all':y.copy(),'verb':y.copy(),'always_less':y.copy(),'ignore_import':y.copy(),'one_reference':y.copy()}
    baseline['verb'][:,2:]=y[:,:1]
    baseline['always_less'][:,2]=-x[:,4];baseline['always_less'][:,3]=-x[:,4]*x[:,3]
    baseline['ignore_import'][:,3]=y[:,2];baseline['one_reference'][:,1]=1
    for k,p in baseline.items():out[k]=grade(p,x,y)
    for k in ('dec','qwen','bloom','smol'):
        a,vv,info=load(k,rows)
        q=out[k]=dict(direct=direct(a,y),score=grade(a[:,:,0]-a[:,:,1],x,y),resources=info,raw=a.tolist(),layers={})
        print(k,q['direct'],'paired',q['score']['hit'],q['score']['complete'],q['score']['stable'],q['score']['test'],q['score']['test_all'])
        for l,v in vv.items():
            t=v[:,1::2]-v[:,2::2];stage=q['layers'][l]={}
            for name,z in [('body',v[:,0]),('question',t)]:
                h,n=fit(z,y);m=stage[name]=grade(h,x,y)
                m['norm']=n.tolist()
                print(k,l,name,'test',m['test'],m['test_all'],'stable',m['stable_test'],m['stable_test_all'])
    return out
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
