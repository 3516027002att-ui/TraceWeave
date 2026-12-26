"""Exploratory recovery of the 25 first-pass D1 scope failures, never a retime.
Generate text-based witnesses before the official independent checks.
"""
import json,sys,hashlib
from collections import Counter
from pathlib import Path
import future_confirm as fc
import future_interval_audit as va
import future_theory_logic as th
a=fc.a
f=fc.f
v=fc.v
c=fc.c
r=fc.r
RESULT=a.BASE/'future_rescue_results.json'
def symbolic_one(p):
    """Share a single ordered diagram manager across single-fact inputs."""
    b=r.BDD(p.n)
    root=0
    roots={}
    allgoals=range(0,len(p.names),2)
    for body in [()]+[(i,) for i in range(len(p.names))]:
        local=c.shifted(p,body)
        marks,steps=r.propagate(local,1,b.flips,b.op,b.inv)
        if any(b.zero[marks[g]] and b.zero[marks[g^1]] for g in allgoals):continue
        delta=0
        for m in marks:delta=b.union(delta,b.inv(m) if b.zero[m] else m)
        if delta:
            roots.setdefault(delta,body)
            root=b.union(delta,root)
    keep,cuts=b.cuts(root)
    assert b.optimal(root)==keep
    return keep,{x:next(e for y,e in roots.items() if b.value(y,x)) for x in cuts},b.stats()

def collect(p,goals):
    base,meta=c.solve(p)
    comp=th.Compatible(p)
    optimum,reasons=comp.minimum()
    assert optimum==base['compatible'][0]
    base['compatible']=(optimum,{m:tuple(t.bit_length()-1 for t in va.read_bits(z)) for m,z in reasons.items()})
    k,why,one=symbolic_one(p)
    base['one']=(k,why)
    answers,_,edges=fc.m.x.lazy(p,goals,[len(goals)],trace=True,bounds=True)
    base['given']=(answers[len(goals)],dict.fromkeys(edges[len(goals)],()))
    rev={i:list(t) for t,i in p.names.items()}
    rows={q:dict(keep=k,cuts=list(w),inputs={str(m):[rev[i] for i in b] for m,b in w.items() if b})
          for q,(k,w) in base.items()}
    return rows,dict(symbolic=meta,compatible=comp.stats,one=one)

def generate():
    assert __debug__
    assert a.digest(fc.TRACE)=='1974471205f36e5a378c7664f2dca8d4b822579b12903b3c8d2e22dcc1d93aab'
    assert a.digest(va.SRC)=='380bad7c88f5b02ad91b06fbaa4c47a1ea6fe02d6c7841c5bc41f5623a680bab'
    assert a.digest(a.TOKEN)=='06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523'
    fc.guard(True)
    tok=fc.tokenizers.Tokenizer.from_file(str(a.TOKEN))
    rows=[]
    checks=Counter()
    sums=Counter()
    totals=Counter()
    for doc,first in zip(v.records(va.SRC),v.records(fc.TRACE),strict=True):
        assert fc.prior.key(doc)==first['hash'] and doc['id']==first['id']
        err=first['scopes'].get('all',{}).get('error')
        if not err:continue
        fc.guard()
        cls,qs,cs,ids,_=fc.m.read_input(doc,tok)
        p=f.Program(cls,cs,qs)
        goals=list(dict.fromkeys(x&~1 for x in p.goals))
        d,work=collect(p,goals)
        item=dict(id=doc['id'],line=first['line'],split='all',first_error=err[:2],edits=[z.export() for z in cs],
                  rows=d,work=work,distinct=len(goals),questions=len(qs))
        for x in set([1<<i for i in range(p.n)]+[m for z in d.values() for m in z['cuts']]):
            fc.m.audit_text(doc['theory'],tok,ids,cls,cs,x)
            checks['texts']+=1
            checks['compound']+=int(x.bit_count()>1)
        proof=va.verify(doc,item)
        for q in proof:
            checks.update({k:proof[q][k] for k in ['nodes','branched','cuts','inputs']})
            sums[q]+=d[q]['keep'].bit_count()
        totals.update(docs=1,edits=len(cs),deletions=sum(x.delete for x in cs),questions=len(qs),distinct=len(goals))
        rows.append(item)
        print(first['line'],doc['id'],p.n,[d[k]['keep'].bit_count() for k in fc.j.NAMES],flush=True)
    assert len(rows)==25
    frozen=json.loads((a.BASE/'future_confirm_summary.json').read_text())['by_scope']['all']
    complete={q:sums[q]+frozen['modes'][q]['kept'] for q in fc.j.NAMES}
    trace=''.join(json.dumps(z,separators=(',',':'))+'\n' for z in rows).encode()
    data=dict(previous=a.digest(fc.TRACE),trace=hashlib.sha256(trace).hexdigest(),
              code={x:a.digest(a.BASE/(x+'.py')) for x in ['future_rescue','future_interval_audit','future_theory_logic']},
              totals=totals,checks=checks,extra_kept=sums,all_with_supplement=complete,
              note='Exploratory post-hoc rerun of 25 failed expanded records. No timing pooled with the locked run.')
    print(data,a.mem())
    if '--write' in sys.argv:
        assert not RESULT.exists() and not va.MORE.exists()
        va.MORE.write_bytes(trace)
        a.write(RESULT,data)
    else:
        assert trace==va.MORE.read_bytes() and data==json.loads(RESULT.read_text(encoding='utf8'))
if __name__=='__main__':generate()
