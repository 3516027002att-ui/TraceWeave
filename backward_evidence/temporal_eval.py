"""Post-hoc evaluation on ProofWriter. Compare sparse cuts, packed worlds, witness search."""
from __future__ import annotations
from temporal_logic import *
from proofext_fetch import CACHE,fetch
from proofext_logic import parse_theory, parse_sentence, dual
from proofext_audit import solve as references
from proofext_measure import edit_candidates
from probe import DEFAULT
from collections import Counter
from itertools import product,combinations
from pathlib import Path
from time import perf_counter_ns as ns
from tokenizers import Tokenizer
import psutil, json, sys, random, statistics, platform, math, hashlib

BASE=Path(__file__).resolve().parent
TOKENIZER=DEFAULT/'tokenizer.json'
NAMES=['temporal_logic.py','temporal_eval.py','proofext_logic.py','proofext_audit.py','proofext_measure.py','proofext_fetch.py','probe.py']
SEED=240924
def sha(b):return hashlib.sha256(b).hexdigest()
def source(stage):
    name='OWA-depth-5-meta-'+stage+'.jsonl'
    path=CACHE/name
    if not path.is_file():fetch('OWA/depth-5/meta-'+stage+'.jsonl')
    expected=json.loads((BASE/f'proofext_{stage}.json').read_text(encoding='utf8'))['source']['sha256']
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    return path,expected

def brute(g,order=2):
    # No temporal or algebraic operator shared with the three solvers.
    # Literal repeated scans on each prefix under 0,1,2 source omissions.
    log=[[] for _ in g.atoms]
    for t in range(1,g.n+1):
        fails=defaultdict(list)
        obtained=set()
        for k in range(order+1):
            for pair in combinations(range(t),k):
                gone=sum(1<<i for i in pair)
                active=set()
                while True:
                    prev=len(active)
                    for i in range(t):
                        if i in pair:continue
                        for _,body,h in g.groups[i]:
                            if all(a in active for a in body):active.add(h)
                    if len(active)==prev:break
                if not pair:obtained=active
                else:
                    for a in obtained-active:
                        if not any(u&gone==u for u in fails[a]):fails[a].append(gone)
        for a in obtained:
            fail=(sum(u for u in fails[a] if u.bit_count()==1),frozenset(u for u in fails[a] if u.bit_count()==2))
            if not log[a] or fail!=log[a][-1][1]:log[a].append((t,fail))
    return log

def selftest():
    count=Counter()
    def check(groups,k):
        g=Graph(tuple(groups),tuple(range(k)),{i:i for i in range(k)},len(groups))
        z=brute(g)
        assert z==sparse(g)==packed(g),(g,z,sparse(g))
        assert [intervals(v,g.n) for v in z]==solve(g,'witness')
        count['cases']+=1
        count['time_worlds']+=sum(1+t+t*(t-1)//2 for t in range(1,g.n+1))
    possible=[(b,h) for b in [(),(0,),(1,),(0,1)] for h in range(2)]
    for program in product(possible,repeat=4):
        check([((1<<i,b,h),) for i,(b,h) in enumerate(program)],2)
    count['exhaustive']=count['cases']
    rng=random.Random(SEED)
    for _ in range(550):
        k=rng.randrange(2,7)
        groups=[]
        for i in range(rng.randrange(3,10)):
            rows=[]
            for c in range(rng.randint(1,3)):
                rows.append((1<<i,tuple(rng.randrange(k) for _ in range(rng.choice([0,0,0,1,1,2,3]))),rng.randrange(k)))
            groups.append(tuple(rows))
        check(groups,k)
    return count

def event_stats(out,g,eligible,queries,c,examples,doc,spans,keys,edits):
    targets=set()
    for qid,goal,ans in queries:
        c['questions']+=1
        both=[out[g.lookup[x]] if x in g.lookup else None for x in (goal,dual(goal))]
        assert (bool(both[0]),bool(both[1]))==(ans is True,ans is False)
        if ans=='Unknown':
            c['unknown']+=1
            continue
        atom=goal if ans else dual(goal)
        targets.add(atom)
        t,s,p=both[0] or both[1]
        never=g.n+1
        final=[v for v,(a,b) in p.items() if b==never and v&eligible==v]
        first=1<<(t-1)
        assert first in s
        c.update(proved=1,eligible_single_count=eligible.bit_count(),eligible_pair_count=math.comb(eligible.bit_count(),2),
            native_final_single=sum(b==never and (a&eligible)==a for a,b in s.items()),native_final_pairs=len(final),
            native_any_final_pair=int(bool(final)),first_dependent_replaced=int(s[first]!=never and bool(first&eligible)),
            first_replaced=int(s[first]!=never),all_first_singles=len(s),all_any_pairs=len(p),
            only_transient_pairs=sum(b!=never for a,b in p.values()),
            delayed_onset_pairs=sum(a>t for a,b in p.values()),late_answers=sum(x>t for x in s.values()),
            active_time_pair=sum(b-a for a,b in p.values()),active_time_single=sum(b-t for b in s.values()),
            all_final_single=sum(v==never for v in s.values()),all_final_pair=sum(b==never for _,b in p.values()),
            raw_prefixes=g.n,raw_visible_pairs=math.comb(g.n+1,3),raw_visible_single=g.n*(g.n+1)//2)
        if any(a>t for a,b in p.values()):c['q_delayed_pair']+=1
        if any(b!=never for a,b in p.values()):c['q_transient_pair']+=1
        if any(a>t and b!=never for a,b in p.values()):c['q_appears_and_lost_pair']+=1
        if any(v&eligible==v and a>t for v,(a,b) in p.items()):c['q_delayed_native_pair']+=1
        if any(v&eligible==v and b!=never for v,(a,b) in p.items()):c['q_transient_native_pair']+=1
        if any(v&eligible==v and a>t and b!=never for v,(a,b) in p.items()):c['q_appears_and_lost_native_pair']+=1
        if len(examples)<6 or (doc['id']=='AttNeg-OWA-D5-15' and qid=='Q6'):
            for reason,cond in [
                ('anne',doc['id']=='AttNeg-OWA-D5-15' and qid=='Q6'),
                ('delayed_to_transient', any(v&eligible==v and a>t and b!=never for v,(a,b) in p.items())),
                ('late_onset',any(v&eligible==v and a>t for v,(a,b) in p.items())),
                ('goes_away',any(v&eligible==v and b!=never for v,(a,b) in p.items())),
                ('no_single',final and not any(v==never for v in s.values())),
                ('multiple',len(final)>12)]:
                if not cond or reason in examples:continue
                def info(v):
                    ii=v.bit_length()-1
                    key=keys[ii]
                    lo,hi=spans[key]
                    z=edits.get(key)
                    return dict(k=key,t=ii+1,source=doc['theory'][lo:hi],edit=z if z else None)
                examples[reason]=dict(doc=doc['id'],qid=qid,question=doc['questions'][qid]['question'],answer=ans,
                   source=doc['theory'],first=t,last=g.n,single=[(info(v),b) for v,b in sorted(s.items())],
                   pair=[([info(u) for u in bits(v)],a,b) for v,(a,b) in sorted(p.items())])
    c['distinct_proved_targets']+=len(targets)

def run(stage,reps=5):
    start=ns()
    p,sign=source(stage)
    tk=Tokenizer.from_file(str(TOKENIZER))
    tests=selftest()
    print('compact exhaustive checks',tests,flush=True)
    examples={}
    rows=[]
    c=Counter()
    refs=Counter()
    measurements={m:Counter() for m in ['sparse','packed','warm_packed','witness']}
    dig=hashlib.sha256()
    cg=Counter()
    distribution=Counter()
    allgraphs=[]
    with p.open(encoding='utf8') as f:
        for k,raw in enumerate(f):
            d=json.loads(raw)
            text=d['theory']
            cls,spans=parse_theory(text)
            ids={x:1<<i for i,x in enumerate(cls)}
            questions=[(qid,parse_sentence(q['question'])[1],q['answer']) for qid,q in d['questions'].items()]
            el=edit_candidates(text,cls,spans,tk,cg)
            eligible=sum(ids[key] for key in el)
            g=graph(cls)
            req={g.lookup[a] for _,goal,_ in questions for a in (goal,dual(goal)) if a in g.lookup}
            allgraphs.append((g,req,cls))
            stats={m:Counter() for m in measurements}
            models={m:solve(g,m,req,stats[m]) for m in measurements}
            out=models['sparse']
            assert out==models['packed']==models['warm_packed']==models['witness']
            gold=references(d,ids)
            for i in req:assert from_proofs(gold.get(g.atoms[i]),g.n)==out[i],(k,g.atoms[i],out[i],gold.get(g.atoms[i]))
            assert all(a in g.lookup for a,v in gold.items() if v)
            assert solve(g)==[from_proofs(gold.get(a),g.n) for a in g.atoms]
            for method in measurements:measurements[method].update(stats[method])
            dig.update(str([(t,sorted(s.items()),sorted(q.items())) if z else None
                            for z in out for t,s,q in [z or (0,{}, {})]]).encode())
            for z in out:
                if not z:continue
                t,s,q=z
                distribution[len(q)]+=1
                refs.update(goals=1,intervals=len(s)+len(q),singles=len(s),pairs=len(q),
                    absent_until_end=sum(b>g.n for b in s.values()),
                    visible_single_cells=g.n*(g.n+1)//2,visible_pair_cells=math.comb(g.n+1,3),
                    single_candidates=g.n,pair_candidates=math.comb(g.n,2),
                    transient_pairs=sum(b<=g.n for a,b in q.values()),
                    late_pair=sum(a>t for a,b in q.values()),
                    late_and_transient=sum(a>t and b<=g.n for a,b in q.values()))
            refs.update(theories=1,sources=g.n,rules=sum(bool(body) for z in g.groups for _,body,h in z),signed_atoms=g.m,
                        independent_first_closures=1+g.n+math.comb(g.n,2),
                        universe_worlds_n_times_atoms=g.m*(1+g.n+math.comb(g.n,2)),
                        relevant_atoms=len(req),all_known=sum(bool(x) for x in gold.values()))
            event_stats(out,g,eligible,questions,c,examples,d,spans,list(cls),el)
            if k%200==199:print('theories',k+1,flush=True)
    assert c['distinct_proved_targets']==refs['goals']
    if stage=='test':
        assert (c['questions'],c['unknown'],c['proved'],c['native_final_single'],c['native_final_pairs'],
                c['native_any_final_pair'],c['first_dependent_replaced'])==(20030,8654,11376,38370,4502,2190,594)
    print('counts',c,refs,measurements,flush=True)
    times={m:[] for m in list(measurements)+['ground']}
    rng=random.Random(SEED)
    for it in range(reps):
        order=list(times)
        rng.shuffle(order)
        for m in order:
            t0=ns()
            if m=='ground':
                for _,_,cls in allgraphs:graph(cls)
            else:
                for g,req,cls in allgraphs:solve(g,m,req)
            times[m].append((ns()-t0)/1e6)
    print('median ms',{m:round(statistics.median(v),2) for m,v in times.items()})
    result=dict(stage=stage,role='Post-hoc (previous ProofWriter experiments saw test). Fixed input order. All rules and source facts are append-only. The theory language is controlled. No trained inference.',
        contract='Given parsed and grounded clauses grouped by source order, return temporal intervals for every signed goal mentioned by any question, including both polarities. Never use the answer/proof in a solver. All source removals scored. Separately filter eligible one-native-ID head edits, same edit policy as proofext. End is exclusive, last+1 means open at the last source. Ordered source indices start at one. No retraction or lexical perturbation that entails a new consequence.',
        validation='Compared sparse propagation, simultaneous bitset masks, targeted witness expansions, and independent antichains on official formal representations. Extra exhaustive and random graphs verified by scanning each prefix and all source deletions of sizes 0,1,2. Packed and sparse steps settle the fixed point at every source. Witness is retrospective and can use complete runs for alternative proofs. Grounding uses final entity set for all methods. No future premises are enabled. Static finite domain. Eligibility and per-question strata applied after solving.',
        timing_scope='Single CPU, ns wall time summed over theories in memory, shuffled solver order per repetition. Initializations, event histories and interval materialization included. warm_packed caches only the structural position-to-bitset layout for each clause count across theories. Grounding measured separately. Text and query parsing, tokenization, verification, disk and controls excluded. Witness is a high-work comparator. No absolute thread latency claim.',
        sources_sha=sign,code={s:sha((BASE/s).read_bytes()) for s in NAMES},tokenizer=sha(TOKENIZER.read_bytes()),
        python=platform.python_version(),world_tests=tests,counts=c,distinct=refs,search=measurements,edit_eligibility=cg,
        timing={m:dict(ms=statistics.median(v),samples=v) for m,v in times.items()},repeats=reps,seed=SEED,
        pair_counts_distribution=distribution,examples=examples,proof_digest=dig.hexdigest(),
        peak_mib=getattr(psutil.Process().memory_info(),'peak_wset',0)/2**20,elapsed_s=(ns()-start)/1e9)
    (BASE/f'temporal_{stage}.json').write_text(json.dumps(result,indent=1,ensure_ascii=False)+'\n',encoding='utf8')

if __name__=='__main__':
    assert __debug__
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 5)
