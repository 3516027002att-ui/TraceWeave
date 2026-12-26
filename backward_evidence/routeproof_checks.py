"""Counterexamples stress test. Random small signed Horn theories have no labels.
Recompute least proof depths from scratch by simultaneous rounds, independently
check every distinct returned source subset by the slow repeated-scan receiver.
"""
from collections import Counter
from hashlib import sha256
import itertools
import random
from pathlib import Path
from time import process_time
from routeproof_logic import run,dual
from routeproof_sensitivity import resume, Stream, direct_then_anchor, variant
from routeproof_main import write
from proofext_measure import replay

SEED=202612181
N=1000
DOMAIN=('a','b','c','d')


def corpus():
    rng=random.Random(SEED)
    def atom(subject):
        return subject,'is',rng.choice(('p','q','r','s')),rng.choice(('+','-'))
    for index in range(N):
        clauses={}
        facts=[]
        while len(facts)<8:
            x=atom(DOMAIN[len(facts)%4])
            if x not in facts:
                facts.append(x)
        for i,a in enumerate(facts):
            clauses[f'f{i}']=(),a
        for i in range(10):
            body=tuple(atom(rng.choice(DOMAIN+('someone',)*5)) for _ in range(1+rng.randrange(2)))
            pool=DOMAIN+('someone',)*5 if any(a[0]=='someone' for a in body) else DOMAIN
            clauses[f'r{i}']=body,atom(rng.choice(pool))
        requests=list(itertools.product(DOMAIN,['is'],['p','q','r','s'],['+','-']))
        rng.shuffle(requests)
        yield clauses,requests


def reference(clauses):
    facts={head:0 for body,head in clauses.values() if not body}
    def subst(a,entity):
        return (entity,*a[1:]) if a[0]=='someone' else a
    i=0
    while True:
        i += 1
        new=set()
        for body,head in clauses.values():
            if not body:
                continue
            for e in DOMAIN:
                if all(subst(a,e) in facts for a in body):
                    new.add(subst(head,e))
        new.difference_update(facts)
        if not new:
            return facts
        facts.update(dict.fromkeys(new,i))


def compare():
    t=process_time()
    stats=Counter()
    methods=('anchor','ground','independent','online_union','cap4','cap12','cap24','direct','resume','gate4','gate6')
    for clauses,queries in corpus():
        expected=reference(clauses)
        stats['theories']+=1
        checked={}
        for a in queries:
            k='conflict' if a in expected and dual(a) in expected else 'known' if a in expected or dual(a) in expected else 'unknown'
            stats[k]+=1
        for method in methods+('batch_route','batch_cap','batch_union'):
            if method.startswith('batch'):
                output,_=run(clauses,queries,method,6)
            else:
                output,_=variant(clauses,queries,method)
            for q,answer in zip(queries,output,strict=True):
                stats['ordered_answer_pairs_verified']+=1
                for target,part in zip((q,dual(q)),answer):
                    if part is None:
                        assert target not in expected
                    else:
                        d,support,mids=part
                        assert d==expected[target]
                        if support not in checked:
                            checked[support]=replay(clauses,support)
                        assert target in checked[support] and mids<=checked[support]
        stats['distinct_support_sets_replayed']+=len(checked)
    result=dict(stress='Exploratory signed Horn rule stress test, deliberately allowing contradictions, repeated premises, cycles and disconnected branches.',
                seed=SEED,methods=methods+('batch_route','batch_cap','batch_union'),
                statistics=stats,cpu_s=round(process_time()-t,3),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    write('routeproof_checks.json',result)
    print(result)


if __name__=='__main__':
    compare()

