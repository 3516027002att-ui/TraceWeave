"""All completions of withheld binary decisions, independent group scanning."""
from ambiguity_logic import *
from natrewrite_main import rows,data,BASE,features
from natrewrite_eval import align,extract,replay
from itertools import combinations
from time import perf_counter_ns as ns
from statistics import median
import json,hashlib,random
SEED=719993
def sha(x):return hashlib.sha256(x).hexdigest()
def oracle(ps,b,targets):
    edges=[]
    root=defaultdict(list)
    start=0
    for i in range(len(ps)):
        if b.get(i):continue
        tag,k,P=statement(tuple(range(start,i+1)),ps)
        span=(start,i+1)
        start=i+1
        if tag=='rule':edges.append((sorted(P),k,span))
        if tag=='fact':
            for h in P:root[k,h].append((span,))
    # Compute best proof tree from scratch at each height. Finite
    # positive node cost guarantees a minimal tree has no repeated
    # property along any root-to-leaf path.
    def value(v):return (len(v),v)
    table={k:min(s,key=value) for k,s in root.items()}
    for d in range(len(ATTRS)):
        then=dict(table)
        for x in set(t[0] for t in targets):
            for cond,h,s in edges:
                if all((x,v) in table for v in cond):
                    path=(s,)+tuple(a for v in cond for a in table[x,v])
                    if (x,h) not in then or value(path)<value(then[x,h]):
                        then[x,h]=path
        if table==then:break
        table=then
    return tuple(value(table[k]) if k in table else None for k in targets)

def cert(errors,n):
    if not errors:return 0
    for size in range(1,n+1):
        for pos in combinations(range(n),size):
            z=sum(1<<j for j in pos)
            if all(k&z for k in errors):return size
    raise AssertionError

class Trace:
    def __init__(self,p,b):
        self.ps,self.init,self.hidden=p.ps,p.init,p.hidden
        self.b,self.observed=b,set()
    def reveal(self,i):
        assert i not in self.observed and i in self.hidden
        self.observed.add(i)
        return self.b[i]
    def resolve(self):
        return self.init|{i:self.reveal(i) for i in self.hidden}

def compute(split,tables,w):
    path,meta=data(split)
    totals=Counter()
    by=defaultdict(Counter)
    eg={}
    rng=random.Random(SEED)
    time_data=defaultdict(list)
    for row in rows(path):
        text=row['theory']
        ps0=split_text(text)
        p=Pending(ps0,tables)
        hard=list(p.hidden)
        p1=Pending(ps0,tables,'tight')
        explicit=p.resolve()
        real=[sum(w.get(f,0) for f in features(x,y)) for x,y in zip(ps0,ps0[1:])]
        assert p1.resolve()==explicit==Pending(ps0,tables,'eager').resolve()=={i:s>0 for i,s in enumerate(real)}
        qs=list(row['questions'].values())
        rng.shuffle(qs)
        queries={}
        for q in qs:
            z=query(q['question'])
            queries.setdefault(z[:2],q['question'])
        its=list(queries)
        gold,bind,_=align(row,ps0)
        goals=extract(row,gold)
        ref={i:bind[i]==bind[i+1] for i in range(len(ps0)-1)}
        totals.update(docs=1,q=len(qs),distinct=len(its),boundaries=len(explicit),coarse=len(hard),
                      tight=len(p1.hidden),worlds=1<<len(hard),
                      boundary_missed=sum(ref[i]!=t for i,t in explicit.items()),
                      coarse_excludes_gold=int(any(ref[i]!=v for i,v in p.init.items())),
                      tight_excludes_gold=int(any(ref[i]!=v for i,v in p1.init.items())))
        actual=oracle(ps0,explicit,its)
        for q in qs:
            x,a,sign=query(q['question'])
            expect=q['answer']
            proof=actual[its.index((x,a))]
            totals['model_errors']+=expect!=((sign=='+') if proof else 'Unknown')
            if proof:
                pos={i for lo,hi in proof[1] for i in range(lo,hi)}
                totals.update(model_proofs=1,proof_replay_errors=int(a not in replay(goals,pos,x)))
        alt=[]
        for mask in range(1<<len(hard)):
            world=dict(explicit)
            for j,i in enumerate(hard):
                if (mask>>j)&1:world[i]=not world[i]
            optimal=oracle(ps0,world,its)
            assert optimal==forest(lattice(ps0,world),its)
            alt.append(optimal)
            for level in ('proof','answer'):
                inst=Trace(p,world)
                got=adapt(inst,its,level,'adaptive')
                assert got==signatures(optimal,level)
                totals['all_world_outputs']+=len(got)
        for K in (1,4,8,'all'):
            n=len(its) if K=='all' else min(K,len(its))
            targets=its[:n]
            if K in (1,'all'):time_data[K].append((text,list(queries.values())[:n]))
            for level in ('answer','proof'):
                z=by[str(K)+'_'+level]
                z.update(docs=1,qs=n,all_boundaries=len(explicit),coarse=len(hard),tight=len(p1.hidden))
                truth=signatures(actual[:n],level)
                changes=[k for k,y in enumerate(alt) if signatures(y[:n],level)!=truth]
                lower=cert(changes,len(hard))
                upper,plan,count=settle(ps0,p.init,targets,level)
                z.update(optimum=lower,stable=int(not changes),solved_initial=int(not plan),
                         initial_queries=n-len(plan),initial_optimistic_changes=int(upper!=truth))
                if plan and not changes and 'conservative' not in eg:
                    eg['conservative']=dict(id=row['id'],level=level,K=K,queries=list(queries.values())[:n],pending=hard,plan={i:sorted(j) for i,j in plan.items()})
                for ver,pres in [('adaptive',p),('batch',p),('tight_adaptive',p1)]:
                    t=Trace(pres,explicit)
                    op=Counter()
                    assert adapt(t,targets,level,ver.removeprefix('tight_'),op)==truth
                    used=sum(1<<j for j,i in enumerate(hard) if i in t.observed)
                    if ver!='tight_adaptive':
                        assert len(t.observed)>=lower and all(used&mask for mask in changes)
                    z[ver]+=op['refined']
                    z[ver+'_rounds']+=op['rounds']
                    if ver=='adaptive':z['equals_lower']+=int(lower==op['refined'])
                accessed=set()
                for j,u in enumerate(targets):
                    t=Trace(p,explicit)
                    assert adapt(t,[u],level)==(truth[j],)
                    z['individual']+=len(t.observed)
                    accessed.update(t.observed)
                z['union_individual']+=len(accessed)
    print(split,totals)
    print(dict(by))
    return dict(source=meta,totals=totals,by=by,illustrations=eg),time_data
split_text=split

def timing(docs,tables):
    rng=random.Random(SEED+9)
    result={}
    for K,w in docs.items():
        for level in ['answer','proof']:
            order=['eager','exact','adaptive','batch','tight_exact','tight_adaptive']
            times=defaultdict(list)
            gold=None
            for iteration in range(8):
                rng.shuffle(order)
                for m in order:
                    start=ns()
                    got=[fresh(text,qs,tables,level,m) for text,qs in w]
                    dt=ns()-start
                    if not gold:gold=got
                    assert gold==got
                    if iteration:times[m].append(round(dt/1e6,4))
            result[str(K)+'_'+level]={m:dict(median=median(s),samples=s) for m,s in times.items()}
            print(K,level,{m:median(s) for m,s in times.items()},flush=True)
    return result

def main():
    assert __debug__
    w=json.loads((BASE/'natrewrite_model.json').read_bytes())['model']
    tables=score_tables(w)
    result=dict(description='Post-test diagnostic. Interval exits are relative to the fixed trained boundary predictor. Counterfactual completions vary unresolved boundaries independently. Inclusion of the gold parse is not guaranteed. No detailed boundary oracle at inference. Separate operation units for tight and coarse strategies.',
                files={n:sha((BASE/n).read_bytes()) for n in ['ambiguity_logic.py','ambiguity_check.py','natrewrite_logic.py','natrewrite_model.json','natrewrite_eval.py']})
    result['dev'],_=compute('dev',tables,w)
    result['test'],s=compute('test',tables,w)
    result['timings_ms']=timing(s,tables)
    (BASE/'ambiguity_results.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')

if __name__=='__main__':main()
