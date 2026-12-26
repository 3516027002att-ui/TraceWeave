"""Independent threshold feasibility by implication, not by sweeping thresholds."""
import json,hashlib,argparse,math
from collections import defaultdict
from itertools import product,combinations
from pathlib import Path
from functools import reduce
from operator import and_
ROOT=Path(__file__).resolve().parent
def get(p):
    return json.loads((ROOT/p).read_bytes())
def verify(n):
    for p,h in get(n+'.json')['files'].items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
Q=range(8)
V=list(product((0,1),repeat=3))
def groups(s,q,spec):
    out=defaultdict(list)
    for b,row in enumerate(s):
        for i,(f,m,r) in enumerate(V):
            v=row[q][f][m][r]
            assert math.isfinite(v)
            addr=[b,f,m,r]
            key=dict(c=b//6,j=b%6,f=f,r=r)
            out[tuple(key[k] for k in spec)].append((v,addr,i))
    return [out[k] for k in sorted(out)]
def bit(i,x):
    return (x>>i)&1
def truth():
    # Existence bounds from the actual small pool; verify the same outcomes at full scale.
    out=[]
    for capacity,high,nhi,nlo in [(10,9,12,8),(102541,89916,127204,86534)]:
        status=[]
        for f,m,r in V:
            n=[nhi,nlo][m]
            low=max(n-capacity,0);up=low if not r else min(n,high)
            status.append([f==0,low>0,up>0,low==0<up])
        out.append([sum(2**i for i,r in enumerate(status) if r[a]) for a in range(4)])
    assert out[0]==out[1]
    return out[0]
def extremes(group,y):
    a=min(((v,k) for v,k,i in group if bit(i,y)),default=(None,None))
    b=min(((-v,k) for v,k,i in group if not bit(i,y)),default=(None,None))
    return [a[0],None if b[0] is None else -b[0],None if not(a[1] and b[1]) else a[0]+b[0],a[1],b[1]]
def relation(group):
    # If a is yes then b must be yes whenever any a score is <= any b score.
    vals=[[v for v,_,i in group if a==i] for a in Q]
    return [sum(2**j for j in Q if min(vals[i])<=max(vals[j])) for i in Q]
def close(graphs):
    reached=[reduce(int.__or__,(g[i] for g in graphs)) for i in Q]
    for a in Q:
        for i in Q:
            if bit(a,reached[i]):reached[i]|=reached[a]
    return reached
def possible(d):
    return [y for y in range(256) if all(not bit(i,y) or not (d[i]&~y) for i in Q)]
def witness(clusters,allowed):
    # Dynamic program over intersections. Keep a shortest lexicographic certificate.
    full=frozenset(range(256))
    best={full:()}
    for b,g in enumerate(clusters):
        use=frozenset(possible(g))
        for active,path in list(best.items()):
            m=active&use;new=path+(b,)
            if m not in best or (len(new),new)<(len(best[m]),best[m]):best[m]=new
    return list(best[frozenset(allowed)])
def fixed(triples,i):
    if not triples:return dict(always_1=None,always_0=None)
    vals=[x[i] for x in triples] if i<3 else [u for x in triples for u in x]
    return dict(always_1=reduce(and_,vals),always_0=reduce(and_,[255-x for x in vals]))
def audit():
    verify('复算前');verify('复算封存')
    actual=get('复算/result.json')
    scores=get('scores.json')
    source=get('../研究对象和样本/判读核对.json')
    result={}
    for k,data in scores.items():
        assert data==source[k]['binary']['s']
        gold=truth()
        ref=actual[k]
        labeled=[];mins=[];sm=[]
        for q in Q:
            labeled.append({});diff=[]
            for spec in ('','c','j','cj','cjf','cjr','cjfr'):
                entries=[extremes(e,gold[q%4]) for e in groups(data,q,spec)]
                assert entries==ref['labeled'][q][spec],(k,q,spec)
                margins=[e[2] for e in entries if e[2]!=None]
                pos=[d for d in margins if d>0]
                assert min(pos,default=None)==ref['gap_statistics']['min_positive_gap_by_q_and_index_set'][spec][q]
                diff.extend(pos)
                labeled[-1][spec]=[len(pos),len(margins),len(entries)]
            mins.append(min(diff,default=None));sm.append(sum(e<=1e-8 for e in diff))
        g=ref['gap_statistics']
        assert mins==g['min_positive_gap_by_q'] and sm==g['small_positive_gap_by_q'] and sum(sm)==g['small_positive_gap_total']
        out={}
        for spec in ('','c','cj'):
            r=ref['blind'][spec]
            assert r['true_masks']==gold
            rel=[[relation(a) for a in groups(data,q,spec)] for q in Q]
            assert [possible(close(x)) for x in rel]==r['by_q']
            joint=[rel[q]+rel[q+4] for q in range(4)]
            cs=[close(x) for x in joint]
            candidates=[possible(x) for x in cs]
            assert candidates==r['by_t']
            laws=[list(x) for x in product(*candidates[1:]) if all((bit(i,x[0]),bit(i,x[1]),bit(i,x[2])) in
                  [(0,0,0),(1,1,0),(0,1,1)] for i in Q)]
            support=[x for x in laws if x[0] and x[1]<255 and x[2]]
            sizes=[x for x in support if [a.bit_count() for a in x]==[4,6,2]]
            for name,triples in [('laws',laws),('support',support),('sizes',sizes)]:
                check=r[name]
                assert check['all']==triples and check['count']==len(triples) and check['contains_true']==(gold[1:] in triples)
                for i,f in enumerate(['B','C','D','all_questions']):
                    assert check['fixed'][f]==fixed(triples,i)
            out[spec]=dict(by_t=candidates,reach=cs,counts=list(map(len,[laws,support,sizes])),
                         witness=[witness(gs,x) for gs,x in zip(joint,candidates)])
        result[k]=dict(labeled=labeled,blind=out)
        print(k,out['cj']['by_t'],out['cj']['witness'],out['cj']['counts'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--out');a.add_argument('--check')
    opts=p.parse_args();result=audit()
    if opts.check:assert get(opts.check)==result
    else:
        with (ROOT/opts.out).open('x',encoding='utf8') as target:json.dump(result,target,ensure_ascii=False,indent=1)
