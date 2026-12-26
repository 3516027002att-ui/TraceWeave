"""Exploratory threshold stress test and two alternative causal baselines.

The iterator below denies length, indexing, lookahead and repeated iteration.
It is used by every online method in this experiment. Known-batch control
methods may use the tuple itself; all computation is measured afresh.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
from statistics import median
from time import perf_counter_ns as now, process_time
from routeproof_main import corpus, scenarios, check_replies, parse_theory, write
from routeproof_logic import run, dual, pair, deliver, VAR, bound, forward


class Stream:
    __slots__ = ('_it',)
    def __init__(self, items):
        self._it = iter(items)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._it)


def resume_index(clauses):
    facts, fixed, generic = {}, defaultdict(list), defaultdict(list)
    # Any possible head has the same predicate/object/sign suffix.
    # Forgetting the subject adds false positives but cannot hide a producer.
    potential = set()
    for key,(body,head) in clauses.items():
        if not body:
            facts[head] = (0,key,())
            continue
        potential.add(head[1:])
        first = body[0]
        other = body[1] if len(body)==2 else None
        if other and other[0] in VAR and first[0] not in VAR:
            first, other = other, first
        if first[0] in VAR:
            generic[first[1:]].append((key,other,head))
        else:
            fixed[first].append((key,other,head))
    return facts,fixed,generic,potential


def event_stream(facts,fixed,generic,proof):
    settled = set()
    pending = defaultdict(list)
    queue = list(facts)
    for atom in queue:
        d = proof[atom][0] + 1
        settled.add(atom)
        for key, first, target in pending.pop(atom, ()):
            if target not in proof:
                proof[target] = (d,key,(first,atom))
                queue.append(target)
        for templates in (fixed.get(atom,()),generic.get(atom[1:],())):
            for key, second, head in templates:
                target = bound(head,atom[0])
                if target in proof:
                    continue
                if second:
                    condition = bound(second,atom[0])
                    if condition not in settled:
                        pending[condition].append((key,atom,target))
                        continue
                    body = (atom,condition)
                else:
                    body = (atom,)
                proof[target] = (d,key,body)
                queue.append(target)
        yield atom


def resume(clauses, targets):
    facts,fixed,generic,potential = resume_index(clauses)
    proof = dict(facts)
    memo,certs,out = {},{},[]
    process = event_stream(facts,fixed,generic,proof)
    exhausted = False
    dispatched = 0
    for target in targets:
        if target in memo:
            out.append(memo[target])
            continue
        opp = dual(target)
        if not exhausted:
            outstanding = [z for z in (target,opp) if z[1:] in potential and z not in proof]
            if outstanding:
                for a in process:
                    dispatched += 1
                    if outstanding[0] in proof and outstanding[-1] in proof:
                        break
                else:
                    exhausted=True
        result = pair(proof,target,opp,certs)
        deliver(memo,target,opp,result)
        out.append(result)
    return out, dict(dispatched=dispatched,drained=int(exhausted),distinct=len(memo)//2)


def direct_then_anchor(clauses, targets):
    """Stream policy checks each unique pair by scanning the tiny theory.
    On first unresolved pair delegate the remaining suffix to full forward.
    No head index, future lookahead or precompiled decisions.
    """
    answers, memo, certs = [],{},{}
    proof = None
    scans = 0
    for a in targets:
        if a in memo:
            answers.append(memo[a])
            continue
        opposite = dual(a)
        if proof is None:
            scans += 1
            direct = {}
            need = set()
            subject,pred,obj,sign = a
            for key,(body,head) in clauses.items():
                if head[1]!=pred or head[2]!=obj or (head[0]!=subject and head[0] not in VAR):
                    continue
                if body:
                    need.add(head[3])
                else:
                    direct[head] = (0,key,())
            if (sign in need and a not in direct) or (opposite[3] in need and opposite not in direct):
                from routeproof_logic import compile_anchor
                proof,_ = forward(compile_anchor(clauses))
        result = pair(proof if proof is not None else direct,a,opposite,certs)
        deliver(memo,a,opposite,result)
        answers.append(result)
    return answers,dict(switch=int(proof is not None),direct_scans=scans,distinct=len(memo)//2)


def batch_gate(clauses, targets, k):
    found=set()
    for q in targets:
        found.add(q[:3])
        if len(found)>=k:
            result,work = run(clauses,targets,'anchor')
            return result,dict(switch=1,distinct=work[0])
    result,work = run(clauses,targets,'online_union')
    return result,dict(switch=0,distinct=work[0])


def variant(clauses, goals, method):
    if method.startswith('gate'):
        return batch_gate(clauses,goals,int(method[4:]))
    stream = Stream(goals)
    if method=='resume':
        return resume(clauses,stream)
    if method=='direct':
        return direct_then_anchor(clauses,stream)
    if method.startswith('cap'):
        output,work = run(clauses,stream,'online_cap',int(method[3:]))
    else:
        output,work = run(clauses,stream,method)
    return output,dict(distinct=work[0],switch=work[2],expanded=work[4],dispatched=work[8])


VARIANTS = ('anchor','online_union','cap4','cap8','cap12','cap24','cap48','direct','resume','gate4','gate6')


def stress():
    start = process_time()
    n = 0
    cells = defaultdict(lambda: defaultdict(Counter))
    max_ratio = defaultdict(float)
    for i,row in enumerate(corpus('test')):
        clauses,_ = parse_theory(row['theory'])
        decoded,verified={},set()
        for j,(family,k,goals,keys) in enumerate(scenarios(row)):
            times, outcomes = defaultdict(list),{}
            for rep in range(3):
                shift=(i+j+3*rep)%len(VARIANTS)
                for method in VARIANTS[shift:]+VARIANTS[:shift]:
                    before = now()
                    output, work = variant(clauses,goals,method)
                    elapsed = now()-before
                    times[method].append(elapsed)
                    if not rep:
                        outcomes[method]=(output,work)
            m = outcomes['online_union'][1]['expanded']
            for method in VARIANTS:
                output,work=outcomes[method]
                check_replies(goals,keys,output,clauses,row['questions'],verified,decoded)
                record = cells[family+'_'+k][method]
                record.update(time_ns=int(median(times[method])),requests=len(goals),workloads=1,**work)
                if method.startswith('cap'):
                    budget = int(method[3:])
                    cost = work['expanded']+budget*work['switch']
                    assert work['switch']==int(m>=budget)
                    assert budget*cost <= (2*budget-1)*min(m,budget)
                    max_ratio[method]=max(max_ratio[method],cost/min(m,budget))
                if method=='resume':
                    assert work['dispatched']<=outcomes['anchor'][1]['dispatched']
            n += 1
    result = dict(scope='Post-hoc stress test on already seen OWA-depth5. Every online algorithm consumes one-pass, unsized Stream. Gate4 and gate6 alone see the whole batch. All clocks include selection, switching and rebuilding, queries and certificate construction; common text parsing is excluded.',
                  workloads=n, variants=VARIANTS, max_proxy_ratio=max_ratio, cells=cells,
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  cpu_s=round(process_time()-start,4))
    write('routeproof_sensitivity.json',result)
    print('workloads',n,'proxy',max_ratio,'cpu',result['cpu_s'])
    print(*VARIANTS)
    for key,block in cells.items():
        print(key,*(round(block[m]['time_ns']/1e6,1) for m in VARIANTS))


if __name__=='__main__':
    stress()

