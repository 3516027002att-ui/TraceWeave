"""Compare same-state pairing and an unsupported causal reading using the sealed questions."""
from pathlib import Path
import argparse,json,hashlib,os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
from itertools import product
import numpy as np
from tokenizers import Tokenizer
from make import HERE,build,S,R,I,STYLES,PREFIX
sys.path.insert(0,str(HERE.parent))
import four_readers as base
from runner import folder,sha,Tree
EPS=1e-4
H=HERE.parent/'缺一个配对'
TABLE=np.array([[1,-1],[-1,1]])
SIGNS=np.array([[a,b,a*b] for a,b in product((1,-1),repeat=2)])
PAIRS=((S,R),(S,I),(R,I))


def read(p):return json.loads(p.read_bytes())


def verify_files(root,fn):
    for name,x in read(root/fn)['files'].items():assert sha(root/name)==x,name


def mentions(s,words):
    return sorted([w for w in words if w in s],key=s.index)


def parse(row):
    s=row['body']
    assert s.startswith(PREFIX)
    clauses=s[len(PREFIX):].rstrip('.').split('. ')
    surname=None
    d={n:[None,None] for n in S}
    for q in clauses:
        subjects=mentions(q,S)
        if 'In that state' in q:
            assert not subjects and surname is not None
            subjects=[surname]
        assert subjects
        if len(subjects)==1:surname=subjects[0]
        else:assert q.endswith('respectively')
        for j,words in enumerate((R,I)):
            found=mentions(q,words)
            if not found:continue
            assert ('growth in personal income' if j==0 else 'increase in earnings') in q
            for who,what in zip(subjects,found,strict=True):
                assert d[who][j] is None
                d[who][j]=what
    joint=[[who,*d[who]] for who in S]
    assert all(set(g)==set(a) for g,a in zip(zip(*joint),(S,R,I)))
    assert s.count('reason')==0
    truth=[];freq=[];co=[]
    for j,(l,r) in enumerate([*PAIRS,PAIRS[-1]]):
        a,b=[(0,1),(0,2),(1,2),(1,2)][j]
        for h,(x,y) in enumerate(product(l,r)):
            prompt=row['prompts'][4*j+h]
            assert prompt.startswith(s+'\n')
            q=prompt[len(s):]
            assert mentions(q,l)==[x] and mentions(q,r)==[y]
            assert ('reason' in q)==(j==3)
            if j==3:continue
            truth.append(1 if any(w[a]==x and w[b]==y for w in joint) else -1)
            freq.append(1 if mentions(s,l).index(x)==mentions(s,r).index(y) else -1)
            co.append(sum(x in t and y in t for t in clauses))
    t=('D' if 'respectively' in s else 'B' if 'that state' in s else 'A' if len(clauses)==2 else 'C')
    if t in ('D','C') and mentions(clauses[0],S)[0]!=mentions(clauses[len(clauses)//2],S)[0]:t+='r'
    return t,mentions(s,S)[0],truth,freq,co


def data():
    verify_files(HERE,'运行前.json')
    assert build()==(HERE/'inputs.json').read_bytes()
    rows=read(HERE/'inputs.json')
    styles,first,t,f,c=zip(*(parse(row) for row in rows))
    assert list(zip(styles,first))==[p for p in product(STYLES,S) for _ in range(4)]
    v=np.array(t).reshape(48,3,2,2)
    assert np.all(v==np.tile(SIGNS,(12,1))[:,:,None,None]*TABLE)
    return rows,v,np.array(f).reshape(v.shape),np.array(c).reshape(v.shape)


def summary(x):
    x=x.reshape(12,4)
    return dict(hit=int(x.sum()),each=x.reshape(6,2,4).sum(axis=(1,2)).tolist(),
                both_orders=int(x.reshape(6,2,4).all(axis=1).sum()),all4=int(x.all(axis=1).sum()),
                stable=int(x.all(axis=0).sum()),pass_rows=np.flatnonzero(x.ravel()).tolist())


def grade(a,t):
    assert a.shape==t.shape and np.isfinite(a).all()
    d=np.einsum('nkij,ij->nk',a,TABLE)
    expected=t[:,:,0,0]
    check=(d*expected)>EPS
    via=check[:,:2].all(axis=1)
    code=(d>EPS).astype(int)-(d< -EPS).astype(int)
    closure=code.prod(axis=1)==1
    scores=d@SIGNS.T/2
    brute=(a[:,None]*(1+SIGNS[:,:,None,None]*TABLE)/2).sum(axis=(2,3,4))
    np.testing.assert_allclose(brute-brute[:,:1],scores-scores[:,:1],atol=1e-8)
    mark=np.all(expected[:,None,:]==SIGNS,axis=2)
    assert (mark.sum(axis=1)==1).all()
    margin=scores[mark]-np.where(mark,-np.inf,scores).max(axis=1)
    assert ((~check.all(axis=1))|(margin>EPS)).all()
    return dict(d=d.tolist(),per=[summary(x) for x in check.T],direct=summary(check.all(axis=1)),
                via=summary(via),closure=summary(closure),joint=summary(margin>EPS),
                wrong_consistent=summary(closure&~check.all(axis=1)),margin=margin.tolist())


def fit_from_legend(k,l):
    # Identify present pairs from words inside each panel. No test labels enter this fit.
    prompts=read(H/'inputs.json')
    u=[];cross=[]
    for g in range(48):
        p=H/'执行'/k/f'{g:02}.npz'
        assert sha(p)==read(p.with_suffix('.json'))['meta']['arrays']
        with np.load(p,allow_pickle=False) as vec:
            h=vec[l].astype(float).reshape(6,19,-1)[:,1::2].reshape(6,3,3,-1)
        for a,r in enumerate(prompts[6*g:6*g+6]):
            parts=[c.strip() for c in r['body'].split('In panel (')[1:]]
            clauses=dict(c.split('), ') for c in parts)
            y=np.array([[c in clauses[i] for c in ('red','green','yellow')] for i in 'abc'])
            assert np.all(y.sum(0)==2) and np.all(y.sum(1)==2)
            z=h[a]-h[a].mean(0)-h[a].mean(1)[:,None]+h[a].mean((0,1))
            u.append(z[y].mean(0)-z[~y].mean(0))
            cross.append(h[a][y].mean(0)-h[a][~y].mean(0))
    vec=np.mean(u,axis=0)
    np.testing.assert_allclose(vec,np.mean(cross,axis=0),atol=1e-10)
    return vec


def model(k,rows,t):
    path=folder(k);tk=Tokenizer.from_file(str(path/'tokenizer.json'))
    layers=['0','1','16','32'] if k=='smol' else ['0','1','12','24']
    trained={l:fit_from_legend(k,l) for l in layers}
    projected={l:[] for l in layers};answer=[];info=[]
    for g in range(12):
        p=HERE/'执行'/k/f'{g:02}'
        item=read(p.with_suffix('.json'));m=item['meta']
        rr=rows[4*g:4*g+4]
        tree=Tree(tk,rr,k)
        assert m['obs']==tree.observe and len(tree.ids)==m['count'] and len(tree.targets)==m['positions']==64
        assert m['output_ids']==tree.ids[tree.observe].tolist() and m['output_pos']==tree.pos[tree.observe].tolist()
        assert m['available']>=1200 and m['peak']<=550*2**20
        assert m['key']==k and m['weight']==base.HASH[k] and m['revision']==base.FOLDERS[k] and m['g']==f'{g:02}'
        assert m['core']==sha(HERE.parent/'four_readers.py') and m['script']==sha(HERE/'runner.py')
        assert m['input']==sha(HERE/'inputs.json') and m['arrays']==sha(p.with_suffix('.npz'))
        assert m['tokenizer']==sha(path/'tokenizer.json') and m['config']==sha(path/'config.json')
        assert m['raw']==sum(r['length'] for r in item['answers'])
        info.append({s:m[s] for s in ['count','raw','seconds','peak','available','weight_bytes']})
        assert len(item['answers'])==64
        for j,r in enumerate(item['answers']):
            row=rr[j//16];q=row['prompts'][j%16]; ids=tk.encode(q,add_special_tokens=False).ids
            assert r['row']==row['id'] and r['col']==j%16 and r['length']==len(ids)
            assert tk.decode(ids,skip_special_tokens=False)==q
            for w,units,z in zip((' No',' Yes'),r['ids'],r['logp'],strict=True):
                assert tk.encode(q+w,add_special_tokens=False).ids==ids+units and len(units)==len(z)>0
                assert all(u<=0 and np.isfinite(u) for u in z)
            val=sum(r['logp'][1])-sum(r['logp'][0])
            assert val==r['difference']
            answer.append(val)
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as arr:
            assert list(arr)==layers
            for l in layers:
                u=trained[l];n=u@u
                h=arr[l]
                assert list(h.shape)==m['shape'] and h.dtype==np.float32 and np.isfinite(h).all()
                z=h.reshape(4,17,-1)[:,1:13].astype(float).reshape(4,3,2,2,-1)
                projected[l].append(z@u/n if n>1e-12 else np.zeros(z.shape[:-1]))
    s=np.array(answer).reshape(48,4,2,2)
    direct=(s[:,:3]*t)>EPS
    causal=s[:,3]
    link=s[:,2]
    flags=t[:,2]==1
    out=dict(raw=s.tolist(),score=grade(s[:,:3],t),resources=info,
             hit12=int(direct.sum()),all12=summary(direct.all(axis=(1,2,3))),
             all16=summary(direct.all(axis=(1,2,3))&(causal< -EPS).all(axis=(1,2))),
             cause_yes=int((causal>EPS).sum()),cause_unknown=int((abs(causal)<=EPS).sum()),
             cause_yes_match=int((causal[flags]>EPS).sum()),
             pair_and_reject=int(((causal[flags]< -EPS)&(link[flags]>EPS)).sum()),layers={})
    for l,tables in projected.items():
        out['layers'][l]=dict(grade(np.concatenate(tables),t),norm=float(trained[l]@trained[l]))
    return out


def display(k,v):
    print(k,'SR SI RI direct via joint wrong-consistent by form')
    print([z['hit'] for z in v['per']],[(v[t]['hit'],v[t]['all4'],v[t]['stable']) for t in ('direct','via','joint','wrong_consistent')],v['direct']['each'])


if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();p.add_argument('--controls',action='store_true')
    a=p.add_mutually_exclusive_group();a.add_argument('--out',type=Path);a.add_argument('--check',type=Path)
    args=p.parse_args()
    rows,t,f,c=data()
    out={tag:grade(v,t) for tag,v in [('text',t),('first',f),('co',c)]}
    for k,v in out.items():display(k,v)
    if args.controls:sys.exit(0)
    verify_files(HERE,'执行封存.json');verify_files(H,'执行封存.json')
    for k in ('dec','qwen','bloom','smol'):
        o=out[k]=model(k,rows,t)
        display(k,o['score'])
        print(k,'individual',o['hit12'],o['all12']['hit'],o['all16']['hit'],o['cause_yes'],o['cause_unknown'],o['cause_yes_match'],o['pair_and_reject'])
        for l,v in o['layers'].items():display(l,v)
    if args.out:
        with args.out.open('x',encoding='utf8') as w:json.dump(out,w,ensure_ascii=False,allow_nan=False,indent=1)
    if args.check:assert read(args.check)==out
