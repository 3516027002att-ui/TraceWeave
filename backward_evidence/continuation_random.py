"""Independent all-E/all-variant/all-lock oracle on small ground signed systems.
The program under test sees ordinary Program indexes. The oracle does not.
"""
from collections import Counter
from itertools import product
import json,random,sys,time
import continuation_logic as alg
import flipworld_logic as f
import flipworld_audit as a

SEED=2803391
def run_case(n,raw,edits,counts):
    pairs=[('u','is',str(i//2),'-' if i&1 else '+') for i in range(2*n)]
    clauses={str(j):(tuple(pairs[a] for a in r[:-1]),pairs[r[-1]]) for j,r in enumerate(raw)}
    cs=[f.Change(str(src),i,'test',0,k,bool(raw[src][i]&1)) for k,(src,i) in enumerate(edits)]
    p=f.Program(clauses,cs,{str(i):v for i,v in enumerate(pairs[::2])})
    new,work=alg.solve(p)
    base,_=alg.direct(p)
    test={k:v[0] for k,v in new.items()}
    W=1<<len(edits)
    contexts=1<<(n*2)
    def scan(w):
        rows=[list(r) for r in raw]
        for j,(src,i) in enumerate(edits):
            if w>>j&1:rows[src][i]^=1
        rules=[(sum(1<<b for b in set(row[:-1])),1<<row[-1]) for row in rows]
        ans=[]
        for e in range(contexts):
            z=e
            while True:
                prev=z
                for b,h in rules:
                    if z&b==b:z|=h
                if z==prev:break
            ans.append(z)
        return ans
    tables=[scan(w) for w in range(W)]
    valid=[i for i,z in enumerate(tables[0]) if not z&(z>>1)&sum(1<<(2*j) for j in range(n))]
    counts.update(cases=1,worlds=W,inputs=contexts,world_context_pairs=W*contexts,
                  empty_compatible=int(not valid),multi_body=int(any(len(z)>=3 for z in raw)),
                  symbolic_contexts=work['symbolic_contexts'])
    for mode,inputs in [('atoms',[0]),('compatible',valid),('any',range(contexts))]:
        bad=[w for w in range(W) if any(tables[w][e]!=tables[0][e] for e in inputs)]
        minimum=min((k for k in range(W) if all(x&k for x in bad)),key=lambda k:(k.bit_count(),k))
        assert minimum==test[mode]==base[mode],(mode,minimum,base,test,raw,edits)
        for x,body in new[mode][1].items():
            e=sum(1<<j for j,a in enumerate(pairs) if p.names[a] in body)
            assert e in inputs and x&minimum and tables[0][e]!=tables[x][e],(x,body,e)
        counts.update(checks=1,cuts=len(new[mode][1]),bad=len(bad),tested_locks=W)
        counts[mode+'_keep']+=minimum.bit_count()
    if valid:assert test['atoms'].bit_count()<=test['compatible'].bit_count()<=test['any'].bit_count()
def run(reps):
    start=time.perf_counter()
    rng=random.Random(SEED)
    totals=Counter()
    for n,r,edits in [
        (1,[(0,0)],[(0,0)]), # altered body only exposes a gain
        (1,[(0,0)],[(0,1)]), # newly generated conflicts count
        (1,[(0,1)],[(0,1)]), # reference conflicts disqualify the input
        (2,[(0,),(1,),(2,3)],[(0,0),(2,1)]), # empty compatible set
        (2,[(0,2),(0,2)],[(0,0),(1,0)]), # repeated rule
        (3,[(0,2),(2,0),(0,4),(2,4),(1,4)],[(2,0),(3,0)]),
        (3,[(1,),(3,),(0,2,4)],[(0,0),(1,0),(2,0),(2,1)]),
        (3,[(0,2,4),(1,2,4),(0,3,4),(1,3,4)],[(i,1) for i in range(4)]),
        (3,[(1,3,4),(0,2,4),(1,2,4),(0,3,4)],[(i,j) for i in range(4) for j in range(2)]),
        (1,[],[])]:
        run_case(n,r,edits,totals)
    for j in range(reps):
        n=rng.choice([1,2,2,3,3,3,4])
        raw=[tuple(rng.randrange(n*2) for _ in range(1+rng.choice([0,1,1,2,2,3])))
             for u in range(rng.randrange(1,10))]
        coords=[(i,t) for i,r in enumerate(raw) for t in range(len(r))]
        rng.shuffle(coords)
        run_case(n,raw,coords[:rng.randint(1,6)],totals)
    data=dict(seed=SEED,random=reps,named=10,counts=totals,elapsed=time.perf_counter()-start,mem=a.mem(),
              code={x:a.digest(a.BASE/(x+'.py')) for x in ['continuation_random','continuation_logic','flipworld_logic','robust_logic']})
    print(data)
    if reps>=3000:a.write(a.BASE/'continuation_random.json',data)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 3000)
