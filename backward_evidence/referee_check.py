"""Independent finite checks of signed Horn answers, bounds and joint optima.

Run in this folder with python -B referee_check.py. No dataset or model required.
The oracle instantiates source templates and scans all clauses from scratch.
The production modules below are called only as systems under test.
"""
import hashlib, json, random
from collections import Counter
from itertools import product
from pathlib import Path
import psutil
import confirm_logic as x
import confirm_online as online
import flipworld_logic as f
import robust_cert as cert
import robust_logic as r
import robust_prune as prune
import robust_stream as stream
HERE=Path(__file__).resolve().parent
SEED=401137
N=1500
VARS={'someone','something'}
ARM=('proof','pair','demand','fused','local','single','fresh_pair','fresh_single','cube')
def guard():
    if psutil.virtual_memory().available < 1.3*2**30:raise MemoryError('available <1.3 GiB')
def invert(a):
    return (*a[:3],{'+':'-','-':'+'}[a[3]])
def ground(cls,edits):
    # No use of Program, dual, revised, bind, domain_of, instances, replay or diagrams.
    mask={(s,j):1<<i for i,(s,j) in enumerate(edits)}
    entities=set()
    for body,h in cls.values():
        for a,b,c,_ in (*body,h):
            if a not in VARS:entities.add(a)
            if b!='is':entities.add(c)
    out=[]
    for s,(body,h) in cls.items():
        seq=(*body,h)
        for e in sorted(entities) if any(a[0] in VARS for a in seq) else (None,):
            row=[]
            for j,a in enumerate(seq):
                if a[0] in VARS:a=(e,*a[1:])
                row.append((a,invert(a),mask.get((s,j),0)))
            out.append(tuple(row))
    return out
def closure(program,world):
    rules=[]
    reach=set()
    for seq in program:
        row=tuple(b if world&m else a for a,b,m in seq)
        if len(row)==1:reach.add(row[0])
        else:rules.append((set(row[:-1]),row[-1]))
    while True:
        added={head for body,head in rules if body<=reach}-reach
        if not added:return reach
        reach.update(added)
def submasks(m):
    allowed=m
    while True:
        yield m
        if not m:return
        m=(m-1)&allowed
def answers(reach,goals):
    return tuple((v in reach,invert(v) in reach) for v in goals)
def exhaustive(program,n,qs):
    # Explicitly enumerate every retention and each allowed completion.
    worlds=[closure(program,m) for m in range(1<<n)]
    table=[answers(y,qs) for y in worlds]
    wrong=[next((j for j,(u,v) in enumerate(zip(table[0],z)) if u!=v),len(qs)) for z in table]
    full=(1<<n)-1
    safe_until=[]
    for k in range(full+1):
        safe_until.append(min(wrong[z] for z in submasks(full^k)))
    order=sorted(range(full+1),key=lambda k:(k.bit_count(),k))
    opts={j:next(k for k in order if safe_until[k]>=j) for j in range(1,len(qs)+1)}
    return worlds,table,wrong,safe_until,opts
def lit(z):
    minus=z.startswith('-')
    q=z.lstrip('-').split('.')
    if len(q)==1:q=['A','is',q[0]]
    if len(q)==2:q=[q[0],'is',q[1]]
    if q[0]=='*':q[0]='someone'
    return (*q,'-' if minus else '+')
def fixture(lines,goals,editable):
    c={}
    for i,line in enumerate(lines):
        *b,h=map(lit,line.split())
        c[str(i)]=(tuple(b),h)
    return c,[(str(i),j) for i,j in editable],[lit(z) for z in goals.split()]
def named():
    yield 'unfounded',fixture(['a b','b a','-b -a','-a -b'],'a -b c',[(0,0),(1,1),(2,0),(3,1)])
    yield 'grounded',fixture(['a','a b','b a','b b c','-b -c'],'a -c b',[(0,0),(1,0),(1,1),(2,1),(3,0),(3,1),(4,1)])
    yield 'dual',fixture(['-b','a','-a','a -a c','b d'],'a b c d e',[(0,0),(1,0),(2,0),(3,0),(3,1),(3,2)])
    yield 'cancel',fixture(['a','a z'],'z a',[(0,0),(1,0)])
    yield 'exchange',fixture(['-a','-b','-c','a b x','b c y'],'x y',[(0,0),(1,0),(2,0)])
    yield 'third',fixture(['-a','-b','-c','a b c y'],'y a',[(0,0),(1,0),(2,0)])
    yield 'discard_pair',fixture(['-a','-b','-c','-d','a b x','b c d y'],'x y',[(0,0),(1,0),(2,0),(3,0)])
    yield 'shared',fixture(['A.r','B.r','B.likes.C','*.r *.s','*.s *.likes.C *.u','*.u *.r'],
                           'A.u B.u B.s C.u A.r',[(0,0),(1,0),(3,0),(3,1),(4,0),(4,2),(5,1)])
    yield 'empty',fixture([],'a -b',[])
def generated(rng):
    props='abcde'[:rng.randint(2,5)]
    def atom(subject=None):
        return (subject or rng.choice('AB'),'is',rng.choice(props),rng.choice('+-'))
    c={}
    keys=[]
    for i in range(rng.randint(0,6)):c[str(i)]=((),atom())
    for i in range(rng.randint(1,7)):
        var='someone' if rng.random()<.4 else None
        body=[atom(var)]+[atom(var if rng.random()<.5 else None) for _ in range(rng.randrange(3))]
        h=atom(var if rng.random()<.8 else None)
        c['r'+str(i)]=(tuple(body),h)
    for s,(b,h) in c.items():keys.extend((s,i) for i in range(len(b)+1))
    rng.shuffle(keys)
    q=[(e,'is',v,rng.choice('+-')) for e,v in product('AB',props)]
    rng.shuffle(q)
    return c,keys[:rng.randrange(1,min(len(keys),7)+1)],q[:rng.randint(2,min(len(q),6))]
def reject(fn,*args):
    try:fn(*args)
    except AssertionError:return
    raise AssertionError(('invalid certificate accepted',fn.__name__))
def test(case,out):
    cls,controls,qs=case
    cs=[f.Change(s,j,'test',i,i,(*cls[s][0],cls[s][1])[j][3]=='-') for i,(s,j) in enumerate(controls)]
    program=ground(cls,controls)
    n=len(cs)
    worlds,table,bad,until,opt=exhaustive(program,n,qs)
    p=f.Program(cls,cs,dict(enumerate(qs)))
    g=p.goals
    widths=list(opt)
    out.update(cases=1,worlds=len(worlds),pairs_checked=3**n,prefixes=len(opt),signed_atoms=len(p.names))
    out.update('base_'+('U','T','F','C')[a+2*b] for a,b in table[0])
    out.update('state_'+('U','T','F','C')[a+2*b] for row in table for a,b in row)
    full=(1<<n)-1
    for k in range(1<<n):
        concrete=[worlds[z] for z in submasks(full^k)]
        common=set.intersection(*concrete)
        possible=set.union(*concrete)
        # Verify the three packed lanes of every atom independently under every K.
        m,_=r.propagate(p,7,[0 if k&(1<<j) else 4 for j in range(n)],
                       lambda u,a,b:a|b if u else a&b,lambda z:5 if z else 7)
        for a,i in p.names.items():
            assert bool(m[i]&1)==(a in worlds[0])
            assert not m[i]&2 or a in common
            assert m[i]&4 or a not in possible
        out.update(bounds=len(m),retentions=1)
        if k==0:
            wrong,mark,_,stable=x.joint_bounds(p)
            for a,i in p.names.items():
                assert bool(mark[i]&(1<<(n+2))) <= (a in common)
                assert bool(mark[i]&(1<<(n+1))) >= (a in possible)
                assert i not in stable or (a in common)==(a in possible)
                for j in range(n):
                    assert bool(wrong[i]&(1<<(j+1)))==((a in worlds[0])!=(a in worlds[1<<j]))
            out.update(fused_bounds=len(m))
        j=len(g)
        if until[k]<j:
            reject(cert.independent_upper,p,g,k,table[0])
            out['unsafe_rejected']+=1
        else:
            cert.independent_upper(p,g,k,table[0])
            out['safe_accepted']+=1
    for name in ARM:
        v,stats=x.run(p,g,widths,name)
        assert v==opt,(name,v,opt)
        if name=='proof':out.update(cycle_fallback=stats['cycle_fallback'],proof_fallback=stats['fallback'])
    for mode in online.ARMS:
        engine=online.Shared(p,mode)
        got={j:engine.update(a) for j,a in enumerate(g,1)}
        assert got==opt,(mode,got,opt)
    stage,_=stream.joint(p,g)
    assert all(opt[j]==v for j,v in stage.items())
    ans,_,cuts=x.lazy(p,g,widths,trace=True,bounds=True)
    assert ans==opt
    for j,k in opt.items():
        assert r.bdd(p,g[:j])[0]==k and r.bdd(p,g[:j],'cegis')[0]==k
        assert r.interval(p,g[:j])[0]==k
        assert cert.ordered(p,g[:j])[0].bit_count()==k.bit_count()
        approx,_=r.approx(p,g[:j])
        assert (approx.bit_count(),approx)<=(k.bit_count(),k)
        if approx!=k:
            assert until[approx]<j
            out['pair_failed']+=1
        for e in cuts[j]:
            assert e&k and bad[e]<j
            out.update(real_witnesses=1,higher_order=e.bit_count()>2)
        assert all(any(not(e&h) for e in cuts[j]) for h in range(1<<n) if h.bit_count()<k.bit_count())
        cert.min_cardinality(cuts[j],k.bit_count())
        reject(cert.min_cardinality,cuts[j],k.bit_count()+1)
        reject(cert.offline_replay,cls,cs,qs[:j],k,[0])
        if k:
            bit=k&-k
            reject(cert.independent_upper,p,g[:j],k^bit,table[0][:j])
            out['tamper_removed']+=1
        out.update(tamper_lower=1,tamper_witness=1)
        if j>=2 and opt[j-1]&~k:out['exchanges']+=1
    return list(opt.values())
def main():
    assert __debug__,'Use normal Python without -O'
    for m in range(256):
        assert list(submasks(m))==[q for q in range(m,-1,-1) if not q&~m]
    guard()
    rng=random.Random(SEED)
    out=Counter()
    examples={}
    for label,c in named():examples[label]=test(c,out)
    assert examples['discard_pair']==[1,2] and examples['exchange']==[1,2]
    for i in range(N):
        if i%100==0:guard()
        c=generated(rng)
        try:test(c,out)
        except Exception:
            print(i,c)
            raise
    modules=['referee_check','confirm_logic','confirm_online','robust_logic','robust_stream','robust_prune',
             'robust_cert','flipworld_logic','proofext_logic']
    results=dict(seed=SEED,random=N,fixtures=examples,counts=out,arms=ARM,incremental=online.ARMS,
                 hashes={k:hashlib.sha256((HERE/(k+'.py')).read_bytes()).hexdigest() for k in modules})
    print(results)
    (HERE/'referee_check.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
