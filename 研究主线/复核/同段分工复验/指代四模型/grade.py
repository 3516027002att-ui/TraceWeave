"""Independent reading, path audit, exact decimal contrasts. No model execution."""
from pathlib import Path
from decimal import Decimal as D, getcontext
from collections import Counter
from statistics import mean
import itertools, json, hashlib, sys
import build, literal
getcontext().prec=64
B=Path(__file__).resolve().parent
OUT=B/'grades.json'
MODELS=('qwen','dec','bloom','smol')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes(),parse_float=D)
def audit(k,c):
    import numpy as np
    from tokenizers import Tokenizer
    s=read(B/'seal.json')
    g=read(B/(k+'.guard.json'))
    assert g['status']=='ok' and g['exit']==0 and g['seal']==sha(B/'seal.json')=='74638f8c6e0350a4136a0cac02d8b870c863f7553a017fecaaaf03077049c3ed'
    for name,f in g['files'].items():assert sha(B/name)==f
    for name,f in s['pins']['files'].items():assert sha(B.parent.parent/name)==f
    model=s['pins']['models'][k]
    root=Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1')
    tok=root/model['snapshot']/'tokenizer.json'
    assert sha(tok)==model['tokenizer']
    en=Tokenizer.from_file(str(tok))
    en.no_truncation()
    en.no_padding()
    f=read(B/(k+'.input.json'))
    d=read(B/(k+'.json'))
    seq=c['texts']+c['queries']
    assert d['weight_sha256']==model['expected_sha256'] and d['seal']==g['seal']
    assert f['ids']==[en.encode(x,add_special_tokens=False).ids for x in seq]
    trees={}
    for r in f['ids']:
        for n in range(1,len(r)+1):
            pre=tuple(r[:n])
            trees.setdefault(pre,len(trees))
    assert len(trees)==d['nodes'] and sum(map(len,f['ids']))==d['unshared']
    with np.load(B/(k+'.states.npz'),allow_pickle=False) as a:
        # Reconstruct sequences from the stored parents. No measurement code.
        chain={-1:()}
        for n,(tok,prior,pos) in enumerate(zip(a['ids'],a['parent'],a['pos'],strict=True)):
            assert prior<n and pos==len(chain[prior])
            chain[n]=chain[prior]+(int(tok),)
            assert trees[chain[n]]==n
        path=[[trees[tuple(v[:j+1])] for j in range(len(v))] for v in f['ids']]
        assert path==f['paths'] and path==f['rows']+f['columns']
        assert len(chain)==len(trees)+1
        worst=0
        for block in ('0','12'):
            mat=a['h'+block].astype(np.float64)
            z=np.stack([np.add.reduce(mat[v[-24:] if i<24 else v]) for i,v in enumerate(path)])
            norm=np.sqrt(np.einsum('ij,ij->i',z,z))
            cs=np.einsum('ik,jk->ij',z[:24],z[24:])/np.outer(norm[:24],norm[24:])
            ref=np.asarray(d['layers'][block],dtype='f8')
            assert ref.shape==cs.shape==(24,6)
            err=float(np.abs(cs-ref).max())
            assert err<1e-12
            worst=max(err,worst)
    groups={}
    for group in 'OEU':
        ids=[r for r,m in zip(f['ids'],c['metadata']) if m['key'].startswith(group)]
        groups[group]=dict(lengths=sorted(set(map(len,ids))),bags=len(set(tuple(sorted(v))for v in ids)),
            windows=len(set(tuple(v[-24:])for v in ids)),window_bags=len(set(tuple(sorted(v[-24:]))for v in ids)))
    return d,groups,worst
def score(matrix,c):
    readings,hist=literal.check(c)
    labels=lambda a:[0 if a[k]==literal.A else 1 if a[k]==literal.B else None for k in ('literature','use','denied')]
    allrows={}
    for m,s,a in zip(c['metadata'],matrix,readings,strict=True):
        g=[(x-y)*1000000 for x,y in zip(s[::2],s[1::2],strict=True)]
        ys=labels(a)
        signs=[v*(-1 if y else 1) if y!=None else None for v,y in zip(g,ys)]
        allrows[m['key']]=dict(labels=ys,g=g,s=signs,polarity=[(s[i+2]-s[i+4])*1000000 for i in range(2)])
    def group(k):
        return [v for name,v in allrows.items()if name[0]==k]
    def hit(rows,t):
        return [sum(v['s'][q]>t for v in rows) for q in range(2)]+[sum(min(v['s'][:2])>t for v in rows)]
    result={}
    extra={}
    for k in 'OE':
        rows=group(k)
        halves=[[v for v in rows if (v['labels'][0]!=v['labels'][1])==b] for b in (False,True)]
        assert len(halves[0])==len(halves[1])==len(rows)//2
        split=[[mean(v['s'][q] for v in half) for half in halves] for q in range(2)]
        gap=[sum(min(v['s'][q]for v in rows if v['labels'][q]==y) for y in [0,1])for q in range(2)]
        resp=[[mean((1-2*v['labels'][j])*v['g'][q] for v in rows) for j in range(2)] for q in range(2)]
        for q in range(2):
            d=resp[q][q]
            other=resp[q][1-q]
            assert split[q]==[d+other,d-other]
        result[k]=dict(hits=hit(rows,0),safe=hit(rows,2),both_equal=hit(halves[0],0)[2],both_diff=hit(halves[1],0)[2],
            gap=gap,matrix=resp,min_group=list(map(min,split)))
        extra[k]=dict(safe_equal=hit(halves[0],2),safe_diff=hit(halves[1],2),
            minimum=[min(v['s'][q] for v in rows)for q in range(2)],means=split,
            swapped=[sum(v['g'][q]*(1-2*v['labels'][1-q])>0 for v in rows) for q in range(2)])
    result['rest']={k:[sum(v['s'][q]>t for v in group(k))for t in (0,2) for q in (0,2 if k=='D' else 1)] for k in 'RKND'}
    result['U']=[sum((v['s'][0] if not q else abs(v['g'][1]))>t for v in group('U'))for q in [0,1]for t in [0,2]]
    result['switch']=[[allrows[k+str(i)]['polarity'][i] for k in 'ND']for i in (0,1)]
    return dict(batch=result,detail=extra,rows=allrows)
def calculate():
    c=build.data()
    assert c==read(B/'cases.json')
    rows,base=literal.check(c)
    stored={'text':base,'models':{}}
    for k in MODELS:
        d,groups,err=audit(k,c)
        o={layer:score(mat,c)for layer,mat in d['layers'].items()}
        stored['models'][k]=dict(bags=groups,layers=o)
        print(k,groups,'worst cosine error',err)
        for level,v in o.items():
            w=v['batch']
            for key in 'OE':
                r=w[key]
                print(level,key,r['hits'],r['safe'],r['both_equal'],r['both_diff'],
                      'gap',[round(float(x),3) for x in r['gap']], 'matrix',[[round(float(x),4) for x in row]for row in r['matrix']])
            if level=='12':
                print(w['rest'],w['U'],'switches',[[round(float(x),1)for x in p]for p in w['switch']])
    return json.loads(json.dumps(stored,default=float,allow_nan=False))
def compare(x,y,path=()):
    if isinstance(x,dict):
        assert x.keys()==y.keys(),(path,x.keys(),y.keys())
        return sum(compare(v,y[n],path+(n,)) for n,v in x.items())
    if isinstance(x,list):
        return sum(compare(a,b,path+(i,)) for i,(a,b)in enumerate(zip(x,y,strict=True)))
    if isinstance(x,int):assert type(y)is int and x==y,(path,x,y)
    else:assert abs(x-y)<1e-8,(path,x,y)
    return 1
def main(action):
    s=calculate()
    if action=='save':
        with OUT.open('x',encoding='utf8')as f:json.dump(s,f,ensure_ascii=False,indent=1,allow_nan=False)
    assert json.loads(OUT.read_bytes())==s
    if action=='compare':
        b=B.parent/'指代配对程序1/output'
        assert sha(b/'cues.json')==read(b/'receipt.json')['output']
        gold={k+'/'+l:v['batch']for k,m in s['models'].items()for l,v in m['layers'].items()}
        print('matched',compare(gold,json.loads((b/'cues.json').read_bytes())))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1] in ('save','check','compare')
    main(sys.argv[1])
