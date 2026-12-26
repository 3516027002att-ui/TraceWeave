"""Verify by forbidden *pairs* of contexts, independent of direct enumeration of address subsets.
Use exact fixed-point integers for all raw decimal cosines until reporting gaps.
"""
import sys,json,math
from pathlib import Path
from decimal import Decimal
from itertools import combinations_with_replacement,product
import calibrate_job as job
from calibrate_job import j,D
dig=j.digest
def conflicts(data,q,epsilon):
    # Scores are represented in units of 1/(2*scale), and epsilon is an integer in those units.
    X=range(4)
    low=[max(data[i][a] for i in (1,3))for a in X]
    high=[min(data[i][a]for i in (0,2))for a in X]
    return [(a,b)for a,b in combinations_with_replacement(X,2)
            if min(high[a],high[b])-max(low[a],low[b])<=epsilon]
def transversal(family):
    acc={frozenset()}
    for v in sorted(set(family),key=len):
        pool={z for w in acc for z in ([w]if w&v else [w|{i} for i in v])}
        acc={w for w in pool if not any(z<w for z in pool)}
    return sorted([sorted(s)for s in acc],key=lambda x:(len(x),x))
def constraints(t,q,early,edges):
    cols=t['vary']
    mat=t['values']
    idx=lambda i,k:4*i+k if q==1 else 4*k+i
    def delta(a,b,i):
        return frozenset(p for p,x,y in zip(cols,mat[idx(i,a)],mat[idx(i,b)],strict=True)if x!=y)
    sets=[]
    for a,b in edges:
        diff=delta(a,b,0)
        assert all(delta(a,b,i)==diff for i in range(1,4))
        sets.append(frozenset()if early else diff)
    return transversal(sets)
def single(mat,q,cut,ids,slots):
    m=10**max([6]+[-v.as_tuple().exponent for row in mat for v in row])
    x=[[int(v*m)for v in row]for row in mat]
    assert len(mat)==16 and all(len(row)==8 for row in mat)
    assert all(Decimal(z)==v*m and abs(z)<=m+1 for r,w in zip(x,mat,strict=True)for z,v in zip(r,w,strict=True))
    s=[sum((1 if j%2==0 else -1)*row[j]for j in range(4*q-4,4*q))for row in x]
    K=range(4)
    idx=lambda i,j:4*i+j if q==1 else 4*j+i
    g=[[s[idx(i,j)]for j in K]for i in K]
    unit=2*m//10**6
    correct=sorted(idx(i,a)for i,a in product(K,repeat=2)if (-1)**i*g[i][a]>unit)
    zero=sum(abs(o)<=unit for o in s)
    flip=[[i,a,b]for i in K for a,b in [(0,2),(1,3)]
          if min(g[i][a],g[i][b]) < -unit and max(g[i][a],g[i][b])>unit]
    gaps=[]
    for z in [(0,0,0,0),(0,1,0,1),(0,0,1,1),(0,1,1,0),tuple(K)]:
        gaps.append(min(g[u][a]-g[v][b]for u,v,a,b in product((0,2),(1,3),K,K)if z[a]==z[b])/unit)
    expected=dict(correct=len(correct),zero=zero,flip=flip,gaps=gaps,ids={},slots={})
    diag={'correct_rows':correct,'edges':{},'g':[[v/unit for v in row]for row in g]}
    for t,eps in [('strict',0),('robust',4*unit)]:
        edges=conflicts(g,q,eps)
        diag['edges'][t]=edges
        for which,v in [('ids',ids),('slots',slots)]:
            sets=constraints(v,q,int(cut)<186,edges)
            expected[which][t]=sets
            assert (sets==[[]])==(gaps[0]>eps/unit)
            assert bool(sets)==(gaps[4]>eps/unit)
        for z,margin in zip(['0000','0101','0011','0110','0123'],gaps,strict=True):
            assert (margin>eps/unit)==all(z[a]!=z[b]for a,b in edges)
    return expected,diag
def readall():
    assert j.d.read(job.lock)['hash']==job.pins()
    data=json.loads(job.scores.read_bytes(),parse_float=Decimal,parse_int=Decimal)
    tok=j.d.read(job.tok)
    results={}
    diag={}
    for m,layers in data.items():
        for l,cuts in layers.items():
            for cut,mat in cuts.items():
                for q in ([1,2] if int(cut)>=186 else [1]):
                    key='/'.join((m,l,cut,str(q)))
                    results[key],diag[key]=single(mat,q,cut,tok[m],tok['slots'])
    assert len(results)==64
    return results,diag
def verify(n,save=False):
    w=D/(job.name+'程序'+n)
    ref=w/'output/cues.json'
    got=j.d.read(ref)
    run=j.d.read(w/'run.json')
    rec=j.d.read(w/'output/receipt.json')
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert run['inputs']==rec['inputs']==job.pins()['inputs']
    assert not any(v.get(k)for v in [run,rec]for k in ('exit','aborted','extra','issue'))
    assert rec['unchanged'] and rec['run']==dig(w/'run.json') and rec['launcher']==dig(Path(j.__file__))
    assert run['outputs']=={'cue.py':rec['source']} and rec['source']==dig(w/'cue.py') and rec['output']==dig(ref)
    expected,diag=readall()
    assert set(got)==set(expected)
    for key,e in expected.items():
        assert set(e)==set(got[key])
        for k,v in e.items():
            if k=='gaps':
                assert all(abs(x-y)<1e-8 for x,y in zip(got[key][k],v,strict=True)),(key,k)
            else:assert json.dumps(got[key][k],sort_keys=True)==json.dumps(v,sort_keys=True),(key,k)
    print('PASS',len(expected),'tasks, all records, strict & robust')
    path=D/'邻句校准复核.json'
    result={'source':dig(Path(__file__)),'scores':dig(job.scores),'checked':dig(ref),'diagnostics':diag}
    if save:j.d.write(path,result)
    if path.exists():assert j.d.read(path)==json.loads(json.dumps(result))
    show(expected,diag)
def show(allrows,diag):
    for m in job.src:
        obs=[]
        print(m,'L0 all ties?',all(r['zero']==16 for k,r in allrows.items()if k.startswith(m+'/0/')))
        for k,r in allrows.items():
            if not k.startswith(m+'/12/'):continue
            mm,l,cut,q=k.split('/')
            both='-'
            if q=='2':
                both=len(set(diag[k]['correct_rows'])&set(diag[k[:-1]+'1']['correct_rows']))
            a,b,c,d,e=r['gaps']
            if int(cut)>=186:obs.append((e>0>=a,c>0>=b,bool(r['flip']),e>4>=a,c>4>=b,r['ids']['strict']!=r['ids']['robust']))
            print(cut,q,r['correct'],both,r['flip'],[round(x,1) for x in (a,b,c,d,e)],len(r['ids']['strict']),len(r['slots']['strict']))
        print('fully-conditioned-only vs common, prep-not-dir, flip, robust feasibility vs raw nonsep, count of changed families',list(map(sum,zip(*obs))))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['local']:show(*readall())
    else:
        assert sys.argv[1:] in (['1'],['2'],['1','save'],['2','save'])
        verify(sys.argv[1],len(sys.argv)==3)
