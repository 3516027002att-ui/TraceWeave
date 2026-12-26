"""Rebuild spans and retrieval scores. The role lexicon is specific to this known passage."""
import json, re, math, itertools, argparse, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parent
def load(f):return json.loads((P/f).read_bytes())
def check(f):
    for path,h in load(f+'.json')['files'].items():
        assert hashlib.sha256((P/path).read_bytes()).hexdigest()==h
def summarize(X,original=None):
    X=np.asarray(X,dtype=float)
    assert X.shape==(9,9) and np.isfinite(X).all()
    diag=X.diagonal()
    delta=diag-X.T
    ranks=(delta<=1e-8).sum(0)
    rivals=[]
    for row in range(9):
        costs=-X.copy();costs[row,row]=np.inf
        a,b=linear_sum_assignment(costs)
        assert list(a)==list(range(9)) and b[row]!=row
        rivals.append((float(X[a,b].sum()),b.tolist()))
    best,perm=max(rivals)
    margin=float(diag.sum()-best)
    pairs=np.array([delta[i,h]+delta[h,i] for i,h in itertools.combinations(range(9),2)])
    if original is not None:
        assert original['ranks']==ranks.tolist()
        np.testing.assert_allclose(pairs,original['pair'],rtol=1e-10,atol=1e-11)
        p=original['perm']
        assert sorted(p)==list(range(9)) and p!=list(range(9))
        np.testing.assert_allclose([margin,best],[original['margin'],X[range(9),p].sum()],rtol=1e-10,atol=1e-11)
    return {'ranks':ranks.tolist(),'wins':np.where(ranks==1)[0].tolist(),'top3':int((ranks<=3).sum()),
            'pair':int((pairs>1e-8).sum()),'tie':int((abs(pairs)<=1e-8).sum()),'min':float(pairs.min()),
            'margin':margin,'competitor':perm,
            'firsts':[np.where(v>=v.max()-1e-8)[0].tolist() for v in X]}
def gram(s):
    t=s.casefold()
    return Counter(zip(t,t[1:],t[2:]))
def cosine(a,b):
    dot=lambda x,y:sum(x[t]*y[t] for t in x.keys()&y.keys())
    return dot(a,b)/math.sqrt(dot(a,a)*dot(b,b))
def scores(docs,queries):
    bag=lambda d:Counter(re.findall('[a-z0-9]+',d.casefold()))
    docs_words=list(map(bag,docs))
    df=sum((Counter(set(d)) for d in docs_words),Counter())
    length=sum(map(Counter.total,docs_words))/len(docs_words)
    def bm(q,d):
        return math.fsum(math.log(10/(df[t]+.5))*q[t]*d[t]*2.2/(d[t]+.3+.9*d.total()/length)
                         for t in q.keys()&d.keys())
    return ([[bm(bag(q),d) for d in docs_words] for q in queries],
            [[cosine(gram(q),gram(d)) for d in docs] for q in queries])
def role_oracle(d):
    # A role grammar supplied with the task, not a learned, unprompted reader.
    qlabels=['general US|nationwide','replication|ordinary case','assignment','centered|origin',
             'But if|charging reminder','required along|two-part','scale|vertical','top |upper','bottom|lower line']
    slabels=['United States','replication','assignment','centered','^But if','subsequent time','scale',
             r'Y\^0',r'Y\^1']
    def match(s,x):
        [i]=[i for i,p in enumerate(x) if re.search(p,s,re.I)]
        return i
    q=load('问法.json')
    a=[[match(v,qlabels) for v in row] for row in q]
    b=[]
    for p,(l,h,x) in zip(d['pos'],d['sentence']):
        # Separate formula clauses joined by "and the bottom".
        cut=x.find(' and the bottom')
        if cut!=-1:x=x[:cut] if p-l<cut else x[cut:]
        b.append(match(x,slabels))
    return [summarize([[int(e[w]==z) for z in b] for e in a]) for w in (0,1)]
def compute():
    check('文字前');check('文字封存')
    doc=load('../断点两边/passage.json')
    ref=load('文字复算/scores.json')
    out={}
    for j,end in enumerate([19,24]):
        raw='\n\n'.join(doc[str(n)] for n in range(8,end+1))
        xs=ref[str(j)]
        pos=[m.start() for m in re.finditer(r'\b0\.08\b',raw)]
        assert xs['pos']==pos and len(pos)==9
        bounds=[0]+[m.end() for m in re.finditer(r'[.!?]\s+',raw)]+[len(raw)]
        for i,p in enumerate(pos):
            l=max(z for z in bounds if z<=p)
            s=raw[l:min(z for z in bounds if z>p)].rstrip()
            assert xs['sentence'][i]==[l,l+len(s),s]
            assert xs['window'][i]==[p-90,p+94,raw[p-90:p+94]]
        assert xs['sentence'][-1]==xs['sentence'][-2]
        roles=role_oracle(xs)
        for w,qs in enumerate(zip(*load('问法.json'))):
            s={'last':np.broadcast_to(np.eye(9)[-1],(9,9))}
            for kind in ['window','sentence']:
                s[kind[0]+'b'],s[kind[0]+'c']=scores([u[2] for u in xs[kind]],qs)
            z={}
            for k,m in s.items():
                np.testing.assert_allclose(m,xs['query'][str(w)][k],rtol=2e-14,atol=2e-14)
                z[k]=summarize(m)
            z['given_roles']=roles[w]
            assert len(roles[w]['wins'])==9
            out[str(2*j+w)]=z
            print(j,w,[(k,len(q['wins']),q['top3'],q['pair'],round(q['margin'],4)) for k,q in z.items()])
    return out
def run(fn):
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--out');g.add_argument('--check')
    a=p.parse_args();z=fn()
    if a.check:assert load(a.check)==z
    else:
        with (P/a.out).open('x',encoding='utf8') as f:json.dump(z,f,ensure_ascii=False,allow_nan=False,indent=1)
if __name__=='__main__':run(compute)
