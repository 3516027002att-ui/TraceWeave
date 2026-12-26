"""Exhaustive tests over all edits, every supplement and every keep mask."""
from collections import Counter
import json,random,time
import future_joint as j
import flipworld_logic as f
import flipworld_audit as a
import continuation_bench as bench
import continuation_main as old
import continuation_one_run as o
import future_verify as v
import robust_cases as rc

def check(raw,n,edits,goals,counts):
    atoms=[('a','is',str(i//2),'-' if i&1 else '+') for i in range(n*2)]
    cls={str(k):(tuple(atoms[t] for t in z[:-1]),atoms[z[-1]]) for k,z in enumerate(raw)}
    cs=[f.Change(str(s),i,'test',0,k,bool(raw[s][i]&1)) for k,(s,i) in enumerate(edits)]
    qs={str(k):atoms[z] for k,z in enumerate(goals)}
    p=f.Program(cls,cs,qs)
    g=rc.distinct(p)
    pairs=sum(3<<(z&~1) for z in set(q&~1 for q in goals))
    def scan(w,e):
        rows=[list(z) for z in raw]
        for i,(s,t) in enumerate(edits):
            if w>>i&1:rows[s][t]^=1
        rules=[(sum(1<<x for x in set(z[:-1])),1<<z[-1]) for z in rows]
        z=e
        while True:
            start=z
            for b,h in rules:
                if b&z==b:z|=h
            if start==z:return z
    positive=sum(1<<(2*t) for t in range(n))
    def ok(z):return not (z&(z>>1)&positive)
    if not ok(scan(0,0)):
        counts['conflict_excluded']+=1
        return
    cases=range(1<<(2*n))
    worlds=range(1<<len(edits))
    ref=[scan(0,e) for e in cases]
    cuts=[[] for _ in range(5)]
    for w in worlds:
        new=[scan(w,e) for e in cases]
        diff=[e for e in cases if new[e]!=ref[e]]
        for i,x in enumerate([(new[0]^ref[0])&pairs,new[0]!=ref[0],
                  any(e.bit_count()<=1 and ok(ref[e]) for e in diff),any(ok(ref[e]) for e in diff),bool(diff)]):
            if x:cuts[i].append(w)
    answer={q:min((m for m in worlds if all(w&m for w in bad)),key=lambda m:(m.bit_count(),m)) for q,bad in zip(j.NAMES,cuts)}
    for mode in j.ARMS:
        got,work=j.run((p,g),mode)
        assert got==answer,(mode,n,raw,edits,goals,got,answer)
    counts.update(eligible=1,worlds=len(worlds),cases=len(worlds)*len(cases),masks=5*len(worlds),
                  verified=5*len(j.ARMS))
def generate(seed=738109,reps=3200):
    rng=random.Random(seed)
    counts=Counter()
    for _ in range(reps):
        n=rng.choice([1,2,2,3,3,4])
        raw=[tuple(rng.randrange(2*n) for _ in range(1+rng.choice([0,1,1,2,3]))) for _ in range(rng.randint(1,10))]
        positions=[(k,t) for k,z in enumerate(raw) for t in range(len(z))]
        rng.shuffle(positions)
        goals=rng.sample(range(2*n),rng.randint(1,n))
        check(raw,n,positions[:rng.randint(0,6)],goals,counts)
    return counts

def main():
    assert __debug__
    start=time.perf_counter()
    counts=generate()
    print(counts,old.guards())
    totals={}
    rng=random.Random(bench.SEED)
    prev=iter(v.records(old.PREFIX))
    extra=iter(v.records(o.TRACE))
    out=a.BASE/'future_joint_d5_trace.jsonl'
    with out.open('w',encoding='utf8',newline='\n') as fh:
        for split in ['delete','all']:
            rows=[]
            for i,(key,p,g,cs,cls,q) in enumerate(rc.real(split)):
                if i%250==0:print(split,i,old.guards())
                if not p.n:continue
                row,one=next(prev),next(extra)
                assert row['id']==key==one['id'] and split==row['split']==one['split']
                result,z=bench.timearms((p,g),rng,5,j.ARMS,j.run)
                assert not z['caps']
                ref={k:v['keep'] for k,v in row['rows'].items()}
                ref['one']=one['one']['keep']
                assert result==ref,(key,result,ref)
                fh.write(json.dumps(dict(id=key,split=split,**z),separators=(',',':'))+'\n')
                z['work']['symbolic']=z['work']['union']
                rows.append(z)
            data=bench.aggregate(rows,j.ARMS,'union')
            data['reduced_to_separate']=bench.paired([(x['ns']['reduced'],x['ns']['separate']) for x in rows])
            print(split,data['totals'],data['comparison'],data['reduced_to_separate'])
            totals[split]=data
    assert next(prev,None) is next(extra,None) is None
    a.write(a.BASE/'future_joint_d5_results.json',dict(exploratory=True,reps=5,seed=bench.SEED,random=counts,
        timings=totals,trace=a.digest(out),code={k:a.digest(a.BASE/(k+'.py')) for k in
        ('future_joint','future_joint_test','continuation_bench','continuation_one','continuation_fast')},
        seconds=time.perf_counter()-start))
if __name__=='__main__':main()
