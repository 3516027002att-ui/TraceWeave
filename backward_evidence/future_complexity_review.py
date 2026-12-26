"""Independent finite stress tests of shared sign edits. No imports from the solver.
Run python -B future_complexity_review.py in this directory.
"""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from hashlib import sha256
import json
import random

def close(p,seed=()):
    s=set(seed)
    while True:
        new={h for b,h in p if all(v in s for v in b)}-s
        if not new:return s
        s.update(new)
def compatible(s):
    return not any(-v in s for v in s)
def one_way(p,q):
    for b,h in p:
        r=close(p,b)
        if compatible(r) and h not in close(q,b):return False
    for b,h in q:
        r=close(p,b)
        if compatible(r) and h not in r:return False
    return True
def uniform(p,q):
    return all(h in close(q,b) for b,h in p) and all(h in close(p,b) for b,h in q)
def inputs(n):
    for m in range(1<<(2*n)):
        yield {(-1 if j&1 else 1)*(j//2+1) for j in range(2*n) if m>>j&1}
def posinputs(n):
    for m in range(1<<n):
        yield {j+1 for j in range(n) if m>>j&1}
def subsets(s):
    u=s
    while True:
        yield u
        if not u:return
        u=(u-1)&s
def all_safe(n,bad):
    return {k for k in range(1<<n) if all(k&w for w in bad)}
class Compiler:
    # Every unsigned atom has an integer ID. Separate IDs represent L_i(a), L_i(b).
    def __init__(self,n,both=True):
        self.n=n
        self.sources=[]
        self.fixed=[]
        self.last=0
        for i in range(n):
            self.sources.append(tuple(self.new() for _ in range(4 if both else 2)))
        self.two=both
    def new(self):
        self.last+=1
        return self.last
    def label(self,i,z):
        assert self.two
        return self.sources[i][2+z]
    def gate(self,kind,*values):
        if len(values)==1:return values[0]
        h=self.new()
        if kind=='or':
            for g in values:self.fixed.append(((g,),h))
        elif not values:self.fixed.append(((),h))
        else:
            v=len(values)//2
            self.fixed.append(((self.gate('and',*values[:v]),self.gate('and',*values[v:])),h))
        return h
    def finish(self,output):
        self.h=self.new()
        self.fixed.append(((output,),self.h))
        for source in self.sources:
            for v in source[len(source)//2:]:self.fixed.append(((self.h,),v))
        assert all(len(b)<=2 for b,_ in self.fixed)
    def rules(self,w,all_negative=False,extra=0):
        # Deletion-only variant. w changes negated premises; its high bits edit negative facts.
        p=list(self.fixed)
        for i,source in enumerate(self.sources):
            a=source[0]
            l=source[len(source)//2]
            x=1 if w>>i&1 else -1
            u=1 if all_negative and w>>(self.n+i)&1 else -1
            p.extend([((),u*a),((x*a,),l)])
            if self.two:
                b,r=source[1],source[3]
                y=-x if extra>>i&1 else x
                p.extend([((),b),((y*b,),r)])
        return p
def encode_game(r,s,table):
    c=Compiler(2*r+s)
    # Separate independent code for the DNF gadget on tiny truth tables.
    no11=[];win=[]
    for i in range(r):
        a=c.label(i,0);b=c.label(r+i,0)
        no11.append(c.gate('or',a,b))
        win.append(c.gate('and',a,b))
    for w in range(1<<(r+s)):
        if table>>w&1:
            win.append(c.gate('and',*[c.label(i if i<r else i+r,(w>>i)&1) for i in range(r+s)]))
    c.finish(c.gate('and',*no11,c.gate('or',*win)))
    return c
def gainfree_equiv(c,ref,p):
    # Independently check all modified implications only. Common clauses are identical.
    x=close(p);y=close(ref)
    changed=set(p)^set(ref)
    assert all(h in y for b,h in changed)
    if c.h in x:
        assert x==y
        assert all(h in x for b,h in changed)
        return True
    assert x<y
    return False
def quantified():
    totals=Counter()
    for r,s in [(1,0),(1,1),(1,2),(2,0),(2,1)]:
        for truth in range(1<<(1<<(r+s))):
            c=encode_game(r,s,truth)
            ref=c.rules(0)
            n=c.n
            expected={x for x in range(1<<r)
                      if all(truth>>(x|(y<<r))&1 for y in range(1<<s))}
            bad=[]
            for w in range(1<<n):
                p=c.rules(w)
                ok=gainfree_equiv(c,ref,p)
                x=w&((1<<r)-1)
                v=(w>>r)&((1<<r)-1)
                y=w>>(2*r)
                b=not (x&v) and ((x|v)<(1<<r)-1 or bool(truth>>(x|(y<<r))&1))
                assert ok==b
                if not ok:bad.append(w)
            locks=all_safe(n,bad)
            small={k for k in locks if k.bit_count()<=r}
            assert small=={(((1<<r)-1)^x)|(x<<r) for x in expected}
            totals.update(formulas=1,winning=bool(expected),assignments=1<<n,locks=1<<n,
                          small_certificates=len(small))
    return totals
def deletion_only():
    totals=Counter()
    for truth in range(16):
        c=encode_game(1,1,truth)
        n=c.n
        p=c.rules(0)
        a=close(p)
        assert compatible(a)
        bad=[]
        for w in range(1<<(2*n)):
            q=c.rules(w,True)
            b=close(q)
            ok=a==b
            assert compatible(b)
            assert ok==one_way(p,q)==uniform(p,q)
            if not ok:bad.append(w)
            if w>>n:assert not ok
            totals.update(variants=1)
        locks=all_safe(2*n,bad)
        assert all(k>>n==(1<<n)-1 for k in locks)
        small={k for k in locks if k.bit_count()<=n+1}
        assert bool(small)==any(truth>>x&1 and truth>>(x+2)&1 for x in (0,1))
        totals.update(formulas=1,locks=1<<(2*n))
    return totals
def all_futures():
    # Four input/label ground atoms, one disjunction and H. Unused ground
    # atoms at b, if included, pass through unchanged.
    tally=Counter()
    for taut in (False,True):
        c=Compiler(1)
        z=c.label(0,0)
        h=c.new()
        c.fixed.append(((z,),h))
        if taut:c.fixed.append(((c.label(0,1),),h))
        c.finish(h)
        ref=c.rules(0)
        q=c.rules(1)
        # Every signed atom, including H, is admissible at the input stage.
        # Consistency is checked only after closure on ref.
        mismatch=admissible=distinguished=0
        for e in inputs(c.last):
            x=close(ref,e);y=close(q,e)
            mismatch+=x!=y
            if compatible(x):
                admissible+=1
                distinguished+=x!=y
        assert (mismatch==0)==(distinguished==0)==taut
        assert (close(ref)==close(q))==taut
        tally.update(programs=1,all_inputs=1<<(2*c.last),admissible=admissible,
                     unequal=mismatch,admissible_unequal=distinguished)
        if taut:
            assert close(c.rules(1,extra=1))!=close(ref)
            tally['unshared_counterexample']=1
    return tally
def graphs():
    totals=Counter()
    for n in (1,2,3,4,5):
        edges=list(combinations(range(n),2))
        for code in range(1<<len(edges)):
            e=[x for j,x in enumerate(edges) if code>>j&1]
            c=Compiler(n,both=False)
            u=[s[1] for s in c.sources]
            c.finish(c.gate('and',*[c.gate('or',u[i],u[j]) for i,j in e]))
            p=c.rules(0)
            bad=[w for w in range(1<<n) if not gainfree_equiv(c,p,c.rules(w))]
            safe=all_safe(n,bad)
            assert safe=={k for k in range(1<<n) if all((k>>i|k>>j)&1 for i,j in e)}
            totals.update(graphs=1,assignments=1<<n,locks=1<<n)
    return totals
def dag_test():
    # Multi-grounding sources, one local sign bit. A tiny signed vocabulary
    # allows exhaustive contexts, all variants, every K. Ground DAG by construction.
    rng=random.Random(91708)
    counts=Counter()
    for rep in range(128):
        sources=[]
        n=3
        for j in range(n):
            rows=[]
            for _ in range(rng.randint(1,3)):
                head=rng.choice((-1,1))*rng.randrange(1,n+1)
                body=tuple(rng.choice((-1,1))*rng.randrange(1,abs(head)) for _ in range(
                    rng.randint(0,2) if abs(head)>1 else 0))
                pos=rng.randrange(len(body)+1)
                local=[]
                for flip in (False,True):
                    items=list(body)+[head]
                    if flip:items[pos]*=-1
                    local.append((tuple(items[:-1]),items[-1]))
                rows.append(local)
            sources.append(list(zip(*rows)))
        p=[r for group in sources for r in group[0]]
        contexts=[(e,close(p,e)) for e in inputs(n) if compatible(close(p,e))]
        bad=set()
        for w in range(1<<n):
            q=[r for j,group in enumerate(sources) for r in group[w>>j&1]]
            if any(close(q,e)!=m for e,m in contexts):bad.add(w)
        safe=all_safe(n,bad)
        for k in range(1<<n):
            options=[group[:1] if k>>j&1 else group for j,group in enumerate(sources)]
            def no_gain(b,h):
                m=close(p,b)
                return not compatible(m) or h in m
            ok=all(no_gain(b,h) for g in options for rows in g for b,h in rows)
            for b,_ in p:
                s=close(p,b)
                if not compatible(s):continue
                for h in s-set(b):
                    ok &= any(all(any(t==h and set(a)<=s for a,t in rows) for rows in group)
                              for group in options)
            assert bool(ok)==(k in safe)
        counts.update(programs=1,all_locks=1<<n,admissible=len(contexts),nonvacuous=bool(contexts),
                      signed_contexts=1<<(2*n))
    return counts

def fullscope(c):
    # Compile every gate of the original gadget into independent auxiliary
    # paths for the two ground instances. Test the actual source slots, including
    # every fact, conclusion and premise. No production code is imported.
    n=c.n
    assert n>=1 and c.two
    D=c.new(),c.new()
    sources=[]
    main={}
    def put(bindings,extra=(),pinned=None):
        assert 1<=len(bindings)<=2
        assert all(len(b)==len(bindings[0])<=3 for b in bindings)
        if pinned is not None:main[len(sources)]=pinned
        sources.append((bindings,extra))
    def fact(v):put([(v,)])
    for i,(a,b,l,r) in enumerate(c.sources):
        fact(-a)
        fact(b)
        put([(-a,l),(-b,r)],pinned=i)
    for d in D:fact(d)
    for _,_,l,r in c.sources:put([(c.h,D[0],l),(c.h,D[1],r)])
    mates={}
    for body,h in c.fixed:
        if body==(c.h,):continue  # Saturation was replaced above.
        assert body and len(body)<=2
        if h not in mates:mates[h]=c.new()
        v=c.new(),c.new()
        fact(v[0])
        if len(body)==2:
            u=c.new(),c.new()
            put([(v[i],body[0],u[i]) for i in range(2)],extra=(v[1],))
        else:u=v
        put([(u[i],body[-1],y) for i,y in enumerate((h,mates[h]))],extra=(v[1],))
    base=[(row[:-1],row[-1]) for rows,_ in sources for row in rows]
    def version(flip):
        out=[]
        for i,(rows,_) in enumerate(sources):
            for row in rows:
                a=tuple(-v if (i,j) in flip else v for j,v in enumerate(row))
                out.append((a[:-1],a[-1]))
        return out
    stats=Counter()
    ref=close(base)
    assert compatible(ref) and c.h in ref
    # Every designated control is a source premise shared exactly twice.
    for i,(rows,e) in enumerate(sources):
        p=close(base,e)
        assert compatible(p)
        for j in range(len(rows[0])):
            if i in main and j==0:continue
            q=version({(i,j)})
            assert p!=close(q,e),(i,j,rows,e)
            stats.update(forced=1,used_single_fact=bool(e),requires_nonempty=close(q)==ref)
    for w in range(1<<n):
        p=version({(i,0) for i,m in main.items() if w>>m&1})
        expected=c.h in close(c.rules(w))
        assert expected==(close(p)==ref)
        # Changed rules alone suffice for mutual entailment.
        assert expected==all(h in close(p,b) for b,h in set(base)-set(p))
        assert all(h in close(base,b) for b,h in set(p)-set(base))
        stats.update(switch_assignments=1)
    stats.update(switches=n,programs=1)
    return stats
def all_slots():
    cnt=Counter()
    for r,s in ((1,0),(1,1),(2,0)):
        for truth in range(1<<(1<<(r+s))):
            cnt.update(fullscope(encode_game(r,s,truth)))
    return cnt

def wide_body():
    # One entity, no recursion. One editable conjunction, all other clauses
    # test complete assignments in two stages and have body size at most two.
    counts=Counter()
    n=3
    def word(w):
        return tuple(i+1 if w>>i&1 else -i-1 for i in range(n))
    for table in range(1,256,2):
        h=4
        fixed=[]
        for w in range(8):
            if table>>w&1:
                a,b,d=word(w)
                fixed.extend([((a,b),5+w),((5+w,d),h)])
        p=fixed+[(word(0),h)]
        bad=set()
        for w in range(8):
            q=fixed+[(word(w),h)]
            expected=bool(table>>w&1)
            assert one_way(p,q)==uniform(p,q)==expected
            e=word(w)
            assert compatible(close(p,e))
            assert (close(p,e)==close(q,e))==expected
            assert close(p)==close(q)
            if not expected:bad.add(w)
        safe=all_safe(n,bad)
        for k in range(8):
            assert (k in safe)==all(table>>w&1 for w in subsets(7^k))
        counts.update(functions=1,assignments=8,locks=8,nonempty_witnesses=len(bad))
    return counts
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    ret=dict(script=sha256(Path(__file__).read_bytes()).hexdigest(),
             all_slots=all_slots(),all_futures=all_futures(),all_negations=deletion_only(),quantified=quantified(),
             one_entity=graphs(),acyclic=dag_test(),wide=wide_body())
    print(json.dumps(ret,indent=1))
    Path(__file__).with_suffix('.json').write_text(json.dumps(ret,indent=1)+'\n',encoding='utf8')

