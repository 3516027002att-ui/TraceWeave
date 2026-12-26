"""Seen English documents and analytic signed-Horn stress cases."""
import json
from collections import Counter
import flipworld_audit as a
import flipworld_logic as f
import flipworld_lookup as look
import robust_logic as r

def distinct(p):
    return list(dict.fromkeys(x&~1 for x in p.goals))
def real(mode='delete'):
    for d,src in zip(a.read(),look.records(),strict=True):
        assert d['id']==src['id']
        cs=[f.Change(*x[:5],x[5]=='-') for x in src['edits'] if mode=='all' or x[-1]=='-']
        cls,sp,q=f.prepare(d)
        p=f.Program(cls,cs,q)
        yield d['id'],p,distinct(p),cs,cls,q

def stress(dtype,n):
    """All input changes remove negative facts. Source order is variable order."""
    cls={}
    cs=[]
    qs={}
    def atom(i,minus=False):return ('u','is',str(i),'-' if minus else '+')
    def add(body,head):
        key=str(len(cls))
        cls[key]=(tuple(body),head)
        return key
    for i in range(n):
        k=add([],atom(i,True))
        cs.append(f.Change(k,0,'fact',-1,-1,True))
    def q(i):return atom('q'+str(i))
    def emit(g,count=16):
        for j in range(count):
            add([g],q(j))
            qs[str(j)]=q(j)
    def conjunction(items):
        working=items[0]
        for j,x in enumerate(items[1:]):
            dest=atom('h'+str(j))
            add([working,x],dest)
            working=dest
        return working
    if dtype=='high':
        emit(conjunction([atom(i) for i in range(n)]))
    elif dtype=='star':
        for i in range(n-1):
            add([atom(i),atom(n-1)],q(i))
            qs[str(i)]=q(i)
    elif dtype in ('interleaved','blocked'):
        assert n%2==0
        for j in range(n//2):
            pair=(2*j,2*j+1) if dtype=='interleaved' else (j,n//2+j)
            add([atom(i) for i in pair],atom('hit'))
        emit(atom('hit'))
    elif dtype=='cancel':
        # XOR of first two deletions. An irrelevant cycle must not self-generate proof.
        add([atom(0),atom(1,True)],atom('z'))
        add([atom(1),atom(0,True)],atom('z'))
        add([atom('z')],atom('w'))
        add([atom('w')],atom('z'))
        emit(atom('w'))
    elif dtype=='cycle':
        # Two positive cycles, only one reachable through a high-order seed.
        add([atom('u')],atom('v'));add([atom('v')],atom('u'))
        add([atom('a')],atom('b'));add([atom('b')],atom('a'))
        add([conjunction([atom(i) for i in range(n)])],atom('a'))
        emit(atom('b'),8)
        for i in range(8,16):
            add([atom('u')],q(i))
            qs[str(i)]=q(i)
    else:raise ValueError(dtype)
    p=f.Program(cls,cs,qs)
    return p,distinct(p),cs,cls,qs
def closed_form(kind,n,q):
    if kind in ('high','cycle','star'):return 1
    if kind=='cancel':return 2
    if kind in ('interleaved','blocked'):return n//2
    raise ValueError()
def stress_check(kind,n,q,k):
    assert 0<=k<(1<<n)
    if kind in ('high','cycle'):return k!=0
    if kind=='star':return bool(k&(1<<(n-1))) or k&((1<<q)-1)==(1<<q)-1
    if kind=='cancel':return k&3==3
    if kind=='interleaved':return all(k&(3<<(2*i)) for i in range(n//2))
    if kind=='blocked':return all(k&((1<<i)|(1<<(i+n//2))) for i in range(n//2))
    raise ValueError()
def check_all(p,goals,cs,cls,qs):
    """Independent source replay. Enumerate all deletions once per document, outside timing."""
    baseline=a.replay(cls,cls)
    targets={i:x for x,i in p.names.items()}
    originals=[(targets[i] in baseline,targets[i^1] in baseline) for i in goals]
    wrong=[0]*len(goals)
    for w in range(1<<p.n):
        new=f.revised(cls,cs,[i for i in range(p.n) if w&(1<<i)])
        reach=a.replay(new,new)
        for j,i in enumerate(goals):
            if (targets[i] in reach,targets[i^1] in reach)!=originals[j]:wrong[j]|=1<<w
    return wrong

def optimum(n,wrong):
    """Subset DP separate from all online solvers, returns all safe deletion masks."""
    flags=[(wrong>>x)&1 for x in range(1<<n)]
    for i in range(n):
        bit=1<<i
        for j in range(1<<n):
            if bit&j:flags[j]|=flags[j^bit]
    allmask=(1<<n)-1
    optimum=min((allmask^j for j,v in enumerate(flags) if not v),key=lambda x:(x.bit_count(),x))
    return optimum,flags
