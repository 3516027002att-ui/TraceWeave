"""Exact sign-edit robustness without pre-expanding the deletion cube."""
from collections import deque
import flipworld_logic as f
from functools import lru_cache

class Limit(Exception):pass
def lowbits(x):
    while x:
        i=x&-x
        yield i
        x-=i
def best(a,b):
    return a if a.bit_count()<b.bit_count() or (a.bit_count()==b.bit_count() and a<b) else b

class BDD:
    def __init__(self,n,nodecap=60000):
        self.n=n
        self.cap=nodecap
        self.full=(1<<n)-1
        self.bad=self.full+1
        self.var=[n,n]
        self.lo=[0,1]
        self.hi=[0,1]
        self.zero=[False,True]
        self.unique={}
        self.apply={}
        self.negate={0:1,1:0}
        self.opt={0:0,1:self.bad}
        self.flips=[self.node(i,0,1) for i in range(n)]
        self.bins=0
        self.uppercalls=0
        self.ops=0
        self.mins=0
        self.hitstates=0
        self.rounds=0
    def node(self,i,l,h):
        if l==h:return l
        key=(i,l,h)
        v=self.unique.get(key)
        if v is not None:return v
        v=len(self.var)
        if v>=self.cap:raise Limit('BDD_nodes')
        self.unique[key]=v
        self.var.append(i)
        self.lo.append(l)
        self.hi.append(h)
        self.zero.append(self.zero[l])
        return v
    def inv(self,x):
        v=self.negate.get(x)
        if v is None:
            v=self.node(self.var[x],self.inv(self.lo[x]),self.inv(self.hi[x]))
            self.negate[x]=v
            self.negate[v]=x
        return v
    def op(self,union,x,y):
        self.ops+=1
        if x>y:x,y=y,x
        if x==y:return x
        if x==0:return y if union else 0
        if x==1:return 1 if union else y
        key=(union,x,y)
        v=self.apply.get(key)
        if v is not None:return v
        if len(self.apply)>=self.cap*3:raise Limit('BDD_apply')
        self.bins+=1
        a,b=self.var[x],self.var[y]
        if a==b:
            low=self.op(union,self.lo[x],self.lo[y])
            high=self.op(union,self.hi[x],self.hi[y])
        elif a<b:
            low=self.op(union,self.lo[x],y)
            high=self.op(union,self.hi[x],y)
        else:
            low=self.op(union,x,self.lo[y])
            high=self.op(union,x,self.hi[y])
        v=self.node(min(a,b),low,high)
        self.apply[key]=v
        return v
    def intersect(self,x,y):return self.op(0,x,y)
    def union(self,x,y):return self.op(1,x,y)
    def value(self,x,mask):
        while x>1:x=self.hi[x] if mask&(1<<self.var[x]) else self.lo[x]
        return x
    def eval_all(self,x):
        return [self.value(x,j) for j in range(1<<self.n)]
    def optimal(self,x):
        """K must cover every bad world. K contains the variable, or its two cofactors must both be safe."""
        if self.zero[x]:return self.bad
        v=self.opt.get(x)
        if v is not None:return v
        l,h=self.lo[x],self.hi[x]
        include=(1<<self.var[x])|self.optimal(l)
        if self.zero[h]:
            v=include
        else:
            self.uppercalls+=1
            v=best(include,self.optimal(self.union(l,h)))
        self.opt[x]=v
        return v
    def counterexample(self,root,keep):
        """Lightest bad deletion set disjoint from current retention candidate."""
        cache={0:self.bad,1:0}
        def visit(x):
            v=cache.get(x)
            if v is not None:return v
            self.mins+=1
            bit=1<<self.var[x]
            v=visit(self.lo[x])
            if not bit&keep:
                alt=visit(self.hi[x])
                if alt!=self.bad:
                    v=alt|bit if v==self.bad else best(v,alt|bit)
            cache[x]=v
            return v
        return visit(root)
    def cuts(self,x):
        """Unseeded exact constraint generation with a shortest-violation oracle."""
        cuts=[]
        keep=0
        while True:
            self.rounds+=1
            s=self.counterexample(x,keep)
            if s==self.bad:return keep,cuts
            assert s and not s&keep
            cuts.append(s)
            keep,states=cover(tuple(sorted(cuts,key=lambda c:(c.bit_count(),c))))
            self.hitstates+=states
            if self.hitstates>90000:raise Limit('master_states')
    def stats(self):
        return dict(nodes=len(self.var),apply=self.bins,operations=self.ops,
                    opt_states=len(self.opt)-2,opt_shared=self.uppercalls,
                    oracle_visits=self.mins,master_states=self.hitstates,cegis_rounds=self.rounds)
def cover(cuts):
    """Exact branch on one unhit edge. Equivalent residual systems are memoized."""
    memo={():0}
    def search(edges):
        cached=memo.get(edges)
        if cached is not None:return cached
        if len(memo)>22000:raise Limit('cover_states')
        first=edges[0]
        out=None
        for bit in lowbits(first):
            rem=tuple(e for e in edges if not e&bit)
            candidate=bit|search(rem)
            out=candidate if out is None else best(out,candidate)
        memo[edges]=out
        return out
    return search(cuts),len(memo)-1

def propagate(p,one,flips,op,inv):
    """Least fixed point over reduced binary diagrams or a packed bit universe."""
    marks=[0]*len(p.names)
    agenda=deque()
    queued=bytearray(len(p.rules))
    negs=[inv(x) for x in flips]
    steps=0
    def put(k,v):
        if not v:return
        x=marks[k]
        z=op(1,x,v) if x else v
        if x!=z:
            marks[k]=z
            for j in p.callers[k]:
                if not queued[j]:
                    queued[j]=1
                    agenda.append(j)
    def write(a,i,value):
        if i<0:put(a,value)
        else:
            put(a,op(0,value,negs[i]))
            put(a^1,op(0,value,flips[i]))
    for a,i,_ in p.facts:write(a,i,one)
    while agenda:
        j=agenda.popleft()
        queued[j]=0
        steps+=1
        parts,a,i,_=p.rules[j]
        x=one
        for b,k in parts:
            if k<0:v=marks[b]
            else:v=op(1,op(0,marks[b],negs[k]),op(0,marks[b^1],flips[k]))
            if not v:
                x=0
                break
            if v!=one:x=op(0,x,v) if x!=one else v
        if x:write(a,i,x)
    return marks,steps

def diagram(p,goals,b=None):
    b=BDD(p.n) if b is None else b
    marks,steps=propagate(p,1,b.flips,b.op,b.inv)
    root=0
    oneq=[]
    for goal in goals:
        changed=0
        for a in (goal,goal^1):
            z=marks[a]
            if b.zero[z]:z=b.inv(z)
            if z:changed=b.union(changed,z)
        if changed:root=b.union(root,changed)
        oneq.append(changed)
    return b,root,oneq,steps

def bdd(p,goals,method='direct',b=None):
    b,root,items,steps=diagram(p,goals,b)
    cuts=[]
    if method=='direct':keep=b.optimal(root)
    elif method=='cegis':keep,cuts=b.cuts(root)
    elif method=='union':
        keep=0
        for x in items:keep|=b.optimal(x)
    else:raise ValueError()
    return keep,dict(steps=steps,cut_count=len(cuts),**b.stats())

def independent(p,goals):
    keep=0
    work={}
    for g in goals:
        m,s=bdd(p,[g])
        keep|=m
        for k,v in s.items():work[k]=work.get(k,0)+v
    return keep,work

def cube(p,goals):
    """Full bitset with one row per deletion mask, not low-order substrata."""
    n=p.n
    if n>20:raise Limit('2^n cap')
    size=1<<n
    one=(1<<size)-1
    # Build contiguous alternating blocks via doubling, no Python world loop.
    flips=[]
    for i in range(n):
        k=1<<i
        mask=((1<<k)-1)<<k
        k*=2
        while k<size:
            mask|=mask<<k
            k*=2
        flips.append(mask)
    def bitop(u,x,y):return x|y if u else x&y
    marks,steps=propagate(p,one,flips,bitop,lambda x:one^x)
    wrong=0
    for g in goals:
        for a in (g,g^1):
            z=marks[a]
            wrong|=one^z if z&1 else z
    return wrong,size,steps,flips

def cubeopt(p,goals):
    """Dense bad-world table, bit-parallel subset propagation and exact layer search."""
    wrong,size,steps,flips=cube(p,goals)
    n=p.n
    one=(1<<size)-1
    if not wrong:return 0,dict(rows=size,steps=steps,layers=0)
    for i,z in enumerate(flips):
        wrong|=(wrong<<(1<<i))&z
    safe=one^wrong
    # Disjoint weight layers using word-parallel binary additions of column bits.
    planes=[]
    for z in flips:
        j=0
        while z:
            if j==len(planes):planes.append(z);break
            planes[j],z=planes[j]^z,planes[j]&z
            j+=1
    highest=0
    for j,v in reversed(list(enumerate(planes))):
        w=safe&v
        if w:
            highest|=1<<j
            safe=w
    k=((1<<n)-1)^(safe.bit_length()-1)
    assert k.bit_count()+highest==n
    return k,dict(rows=size,steps=steps,layers=len(planes))

def approx(p,goals):
    size,marks,steps=f.solve(p)
    wrong=0
    for g in goals:
        for a in (g,g^1):
            v=marks[a]
            wrong|=v^(-int(v&1))
    wrong&=(1<<size)-1
    forced=(wrong>>1)&((1<<p.n)-1)
    unforced=((1<<p.n)-1)^forced
    pairs=[]
    rest=wrong>>(p.n+1)
    for i in range(p.n):
        length=p.n-i-1
        if unforced&(1<<i):
            row=(rest&((1<<length)-1))<<(i+1)
            for bit in lowbits(row&unforced):pairs.append((1<<i)|bit)
        rest>>=length
    extra,states=cover(tuple(pairs))
    return forced|extra,dict(steps=steps,rows=size,edges=len(pairs),master_states=states)

def interval(p,goals):
    """Low-order optimum is a lower bound. Certify sufficiency by must/may Horn closure.
    Bit 0 is the actual original. Bit 1 is an under-approximation for all allowed
    variants. Bit 2 is a pointwise over-approximation. Fall back to exact BDD.
    """
    keep,stats=approx(p,goals)
    choices=[0 if keep&(1<<i) else 4 for i in range(p.n)]
    # If edit is free, the positive and negative guards can both occur;
    # neither is guaranteed. Negated guard is original=true, must=false, may=true.
    marks,steps=propagate(p,7,choices,lambda u,x,y:(x|y if u else x&y),lambda x:(5 if x else 7))
    stats['steps']+=steps
    for g in goals:
        if marks[g] not in (0,7) or marks[g^1] not in (0,7):
            candidate,extra=bdd(p,goals)
            stats['fallback']=1
            for k,v in extra.items():stats[k]=stats.get(k,0)+v
            assert candidate.bit_count()>=keep.bit_count()
            return candidate,stats
    stats['fallback']=0
    return keep,stats
