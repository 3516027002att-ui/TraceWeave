"""Deterministic synthetic checks, one logical CPU. No corpus access."""
import os,psutil
proc=psutil.Process()
if hasattr(proc,'cpu_affinity'):proc.cpu_affinity([proc.cpu_affinity()[min(2,len(proc.cpu_affinity())-1)]])
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
from itertools import product
from collections import Counter
import sys,json,random,hashlib
from future_theory_logic import Compatible
import continuation_logic as c
import flipworld_logic as f

ROOT=Path(__file__).resolve().parent
RESULT=ROOT/'future_theory_results.json'
SEED=331543
def atom(x,s,neg=0):return (x,'is',s,'-' if neg else '+')
def program(raw):
    clauses={str(j):(tuple(z[:-1]),z[-1]) for j,(z,e) in enumerate(raw)}
    changes=[f.Change(str(j),a,'test',0,0,False) for j,(z,e) in enumerate(raw) for a in e]
    return f.Program(clauses,changes,{})

def explicit(p,w,skip=False):
    """Separate scalar oracle with set semantics and no bitset closure engine."""
    out=[]
    for terms,h,i,g in list(p.rules)+[((),a,i,g) for a,i,g in p.facts]:
        if skip and g:continue
        before={a^(j>=0 and w>>j&1) for a,j in terms}
        out.append((before,h^(i>=0 and w>>i&1)))
    return out

def oracle(rows,e=0):
    v={j for j in range(e.bit_length()) if e>>j&1}
    while True:
        new=v|{h for b,h in rows if b<=v}
        if new==v:return sum(1<<i for i in v)
        v=new

def full(p,counts):
    W=range(1<<p.n)
    E=range(1<<len(p.names))
    assert len(E)<=1024 and len(W)<=32
    even=sum(1<<i for i in range(0,len(p.names),2))
    rules=[explicit(p,w) for w in W]
    tables=[[oracle(row,e) for e in E] for row in rules]
    good=[e for e in E if not tables[0][e]&(tables[0][e]>>1)&even]
    bad=[w for w in W if any(tables[0][e]!=tables[w][e] for e in good)]
    ours=Compatible(p)
    keep,cuts=ours.minimum()
    optimal=c.solve(p,('compatible',))[0]['compatible'][0]
    assert keep==optimal
    for w,e in cuts.items():assert w&keep and e in good and tables[0][e]!=tables[w][e]
    safe=[]
    for k in W:
        ok=all(w&k for w in bad)
        witness=ours.separate(k)
        assert (witness is None)==ok
        if ok:safe.append(k)
        else:
            w,e=witness
            assert not k&w and e in good and tables[0][e]!=tables[w][e]
    assert min(safe,key=lambda z:(z.bit_count(),z))==keep
    counts.update(cases=1,worlds=len(W),contexts=len(E),pairs=len(W)*len(E),all_locks=len(W),
                  shared_cases=int(any(sum(j in g for _,_,_,g in p.rules)>1 for j in range(p.n))),
                  no_compatible=int(not good),compatible=len(good),bad_worlds=len(bad))
    largest=max(counts['max_component'],ours.stats.pop('max_component',0))
    counts.update(ours.stats)
    counts['max_component']=largest
    return keep,tables,good

def same_closure():
    a,b,x='a','b','something'
    A=lambda e,n=0:atom(e,'A',n)
    G=lambda e:atom(e,'G')
    H=atom(a,'H')
    outer=[((A(a),),()),((A(b,1),),()),((G(b),G(a)),())]
    p,q=[program(outer+[((G(u),A(x),H),(1,))]) for u in (a,x)]
    assert p.names==q.names
    counts=Counter()
    i,one,valid=full(p,counts)
    j,two,allowed=full(q,counts)
    assert (i,j)==(0,1)
    assert one[0]==two[0] and valid==allowed
    assert one[1][0]==two[1][0]
    assert not Compatible(p).gains and not Compatible(q).gains
    assert explicit(p,0,True)==explicit(q,0,True)
    bit=1<<p.names[G(a)]
    h=1<<p.names[H]
    assert one[0][bit]&h and one[1][bit]&h and not two[1][bit]&h
    assert not oracle(explicit(p,0,True),bit)&h
    assert all(one[0][e]==one[1][e] for e in range(len(one[0])))
    return dict(optima=[i,j],all_reference_equal=True,all_fixed_equal=True,
                singleton_empty_equal=True,both_local_gain_families_empty=True,counts=counts)

def branch():
    a,b,x='a','b','something'
    left,right=atom(a,'H'),atom(b,'H')
    p=program([((atom(a,'A'),),()),((atom(b,'A',1),),()),
               ((atom(x,'A'),atom(x,'H')),(0,)),((left,right),()),((right,left),())])
    counts=Counter()
    k,_,_=full(p,counts)
    assert not k and counts['branch_states']>0
    return counts

def rings():
    """One common gate. r independent two-node cycles share its evidence.
    For gate present every switch seeds one of the two equivalent heads.
    """
    out=[]
    for n in (1,2,4,8,16,32,64):
        gate=atom('a','G')
        rows=[]
        for i in range(n):
            A,H=f'A{i}',f'H{i}'
            left,right=atom('a',H),atom('b',H)
            rows.extend([((atom('a',A),),()),((atom('b',A,1),),()),
                         ((gate,atom('something',A),atom('something',H)),(1,)),
                         ((left,right),()),((right,left),())])
        p=program(rows)
        solver=Compatible(p)
        f0=solver.reference(0)
        # Original facts are common to all worlds. Bodies differing only in
        # these facts yield the same closure in every allowed world.
        assert set(b&~f0 for b in solver.old)=={1<<p.names[gate]}
        assert not solver.gains and solver.minimum()[0]==0
        stats=solver.stats
        assert stats['tested']==1 and stats['merged_contexts']==n-1
        assert stats['states']==n+1 and stats['components']==n
        assert stats['max_component']==2 and stats['branch_states']==n
        if n<=8:
            base=oracle(explicit(p,0),1<<p.names[gate])
            assert all(oracle(explicit(p,w),1<<p.names[gate])==base for w in range(1<<p.n))
        out.append(dict(n=n,worlds=1<<n,missing_atoms=2*n,stats=stats))
    return out

def set_cover():
    # Universal source i is shared over all vertices in the triangle.
    sets=['ab','ac','bc']
    raw=[]
    for i,S in enumerate(sets):
        for e in 'abc':
            raw += [((atom(e,f'A{i}'),),()),((atom(e,f'B{i}',int(e not in S)),),())]
        raw.append(((atom('something',f'A{i}'),atom('something',f'B{i}'),
                     atom('something','G'),atom('something','H')),(0,)))
    p=program(raw)
    a=Compatible(p)
    assert not a.gains
    best,cuts=a.minimum()
    for k in range(8):
        assert (a.separate(k) is None)==(set().union(*(set(S) for i,S in enumerate(sets) if k>>i&1))==set('abc'))
    assert best==3==c.solve(p,('compatible',))[0]['compatible'][0]
    return dict(sets=sets,optimum=best,cuts=sorted(cuts),stats=a.stats)

def randoms(n=512):
    rng=random.Random(SEED)
    counts=Counter()
    a,b,x='a','b','something'
    for case in range(n):
        cols=['A','B']
        facts=[((atom(a,'A'),),()),((atom(b,'A',1),),())]
        rows=[]
        for j in range(1+rng.randrange(5)):
            src=x if rng.random()<.65 else rng.choice([a,b])
            depth=rng.choice([1,1,2,2,3])
            z=tuple(atom(src if not t or rng.random()<.55 else rng.choice([a,b]),
                         rng.choice(cols),rng.randrange(2)) for t in range(depth+1))
            rows.append(z)
        if case%4==0:rows.append((atom(rng.choice([a,b]),'B',rng.randrange(2)),))
        coords=[(i,t) for i,z in enumerate(rows) for t in range(len(z))]
        rng.shuffle(coords)
        use=coords[:rng.randint(1,5)]
        raw=facts+[(z,tuple(t for i,t in use if i==j)) for j,z in enumerate(rows)]
        full(program(raw),counts)
    return counts

def game(nx,ny,truth):
    """Encode a truth table on x,y by positive rules, for tiny exhaustive checks.
    For a polynomial reduction, use the original DNF terms, not an expanded table.
    """
    L=lambda i,z:atom('ab'[z],'L'+str(i))
    gate=lambda s:atom('a',s)
    h=gate('H')
    rows=[]
    for i in range(2*nx+ny):
        v='A'+str(i)
        rows += [((atom('a',v),),()),((atom('b',v,1),),()),
                 ((atom('something',v),atom('something','L'+str(i))),(0,))]
        rows += [((h,L(i,z)),()) for z in [0,1]]
    pre=[]
    for i in range(nx):
        p,q=2*i,2*i+1
        g=gate('pair'+str(i))
        rows += [((L(p,0),g),()),((L(q,0),g),()),((L(p,0),L(q,0),gate('pass')),())]
        pre.append(g)
    for t in range(1<<(nx+ny)):
        if not truth>>t&1:continue
        terms=[L(2*i,(t>>i)&1) for i in range(nx)]
        terms+=[L(2*nx+i,(t>>(nx+i))&1) for i in range(ny)]
        rows.append((tuple(terms+[gate('pass')]),()))
    rows.append((tuple(pre+[gate('pass'),h]),()))
    return program(rows),h

def games():
    counts=Counter()
    for nx,ny in [(1,1),(2,1)]:
        for t in range(1<<(1<<(nx+ny))):
            win=any(all(t>>(x|(y<<nx))&1 for y in range(1<<ny)) for x in range(1<<nx))
            p,h=game(nx,ny,t)
            ok=0
            bad=[]
            ref=oracle(explicit(p,0))
            assert 1<<p.names[h]&ref
            for w in range(1<<p.n):
                x=sum(((w>>(2*i))&1)<<i for i in range(nx))
                y=w>>(2*nx)
                code=[(w>>(2*i))&3 for i in range(nx)]
                expected=3 not in code and (0 in code or t>>(x|(y<<nx))&1)
                e=oracle(explicit(p,w))
                assert bool(expected)==(ref==e)==bool(e>>p.names[h]&1)
                if not expected:bad.append(w)
            best=min((k for k in range(1<<p.n) if all(k&w for w in bad)),key=lambda k:(k.bit_count(),k))
            theory=Compatible(p)
            assert not theory.gains
            assert theory.minimum()[0]==best
            assert (best.bit_count()<=nx)==win
            counts.update(formulas=1,yes=win,worlds=1<<p.n,locks=1<<p.n)
    return counts

def run():
    assert __debug__
    paths=['future_theory_logic.py','future_theory_check.py','continuation_logic.py',
           'proofext_logic.py','flipworld_logic.py','robust_logic.py']
    return dict(seed=SEED,same=same_closure(),alternative_heads=branch(),triangle=set_cover(),rings=rings(),
                random=randoms(),games=games(),sha={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in paths})

if __name__=='__main__':
    data=run()
    if '--save' in sys.argv:
        with RESULT.open('w',encoding='utf8') as file:print(json.dumps(data,indent=1),file=file)
    else:assert data==json.loads(RESULT.read_bytes())
    print(data)
    mem=proc.memory_info()
    print('PASS affinity',proc.cpu_affinity(),'peak MiB',getattr(mem,'peak_wset',mem.rss)/2**20)
