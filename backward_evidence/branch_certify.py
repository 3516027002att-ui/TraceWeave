"""Independent, finite proof census and exhaustive two-edit checks.

This is a lower bound on the NUMBER OF DISTINCT PROOF OBJECTS under an explicit
three-stage materialization contract, never on CPU time, FLOPs or free-form text.
"""
from __future__ import annotations
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import time
import psutil
import branch_logic as bl

OUT=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def census(p,reference):
    roots=set()
    locals_=set()
    final=set()
    for e,answers in zip(p.actions,reference,strict=True):
        for j,(value,rid,vid,lid,gid) in zip(e[-1],answers,strict=True):
            roots.add((j,rid,vid))
            locals_.add((j,rid,vid,lid))
            final.add((j,rid,vid,lid,gid))
    return [len(roots),len(locals_),len(final)]


def check(p):
    expected=bl.oracle(p)
    model=bl.ProofMemo(p)
    pred=[model.step(*e) for e in p.actions]
    assert pred==expected
    lower=census(p,expected)
    assert lower==[model.counts[x] for x in ("routes","locals","outputs")]
    return lower


def exhaustive():
    # Ternary worlds. In each trajectory two sibling edits occur in a common
    # round and in the next round their order is reversed in the other branch.
    values=(None,0,1)
    edits=list(product(range(5),values))
    worlds=sequences=queries=nodes=0
    for initial in product(values,repeat=5):
        prefix=tuple((k,(v,k+1)) for k,v in enumerate(initial))
        worlds+=1
        for a,b in product(edits,repeat=2):
            actions=tuple((j%2,x[0],(x[1],6+j),(0,)) for j,x in enumerate((a,b,b,a)))
            p=bl.Program("two_edits",1,2,2,prefix,actions)
            unique=check(p)
            sequences+=1
            queries+=4
            nodes+=sum(unique)
    return dict(worlds=worlds,scenarios=sequences,queries=queries,distinct_nodes_summed=nodes,
                joint_errors=0,nonminimal_materializations=0)


def invalidation_examples():
    # When a branch can roll back to an earlier private selector ID, a one-slot
    # private cache is no longer complete. Restoring an older version ID violates
    # the production contract. The values remain correct but a proof is rebuilt.
    prefix=tuple((i,(v,i+1)) for i,v in enumerate((1,0,0,0,0)))
    actions=((0,2,(1,6),(0,)),(0,2,(0,7),(0,)),(0,2,(1,6),(0,)))
    p=bl.Program("rollback",1,1,3,prefix,actions)
    reference=bl.oracle(p)
    m=bl.ProofMemo(p)
    assert [m.step(*r) for r in p.actions]==reference
    n=census(p,reference)
    built=[m.counts[x] for x in ("routes","locals","outputs")]
    assert sum(built)>sum(n)
    # A global stamp cannot be reused for a different global value.
    p=bl.Program("stamp_collision",1,1,2,prefix,((0,4,(0,6),(0,)),(0,4,(1,6),(0,))))
    actual=bl.ProofMemo(p)
    pred=[actual.step(*r) for r in p.actions]
    ref=bl.oracle(p)
    assert pred[0]==ref[0] and pred[1][0][0]!=ref[1][0][0]
    return dict(reused_selector_id=dict(different_nodes=n,actual_evaluations=built,correct=True),
                global_collision=dict(actual=pred,reference=ref,wrong_value=1))


def reordered():
    """Permute unrelated branch edits while retaining each branch's local order."""
    p=bl.program("mixed",256,16,96)
    data=[list(p.actions[b::p.k]) for b in range(p.k)]
    expected={r[2][1]:a for r,a in zip(p.actions,bl.oracle(p))}
    expected_counts=check(p)
    for rep in range(32):
        rng=random.Random(9721+rep)
        ordering=[b for b in range(p.k) for _ in range(p.rounds)]
        rng.shuffle(ordering)
        indices=[0]*p.k
        m=bl.ProofMemo(p)
        for b in ordering:
            event=data[b][indices[b]]
            indices[b]+=1
            assert m.step(*event)==expected[event[2][1]]
        assert expected_counts==[m.counts[t] for t in ("routes","locals","outputs")]
    return dict(schedules=32,queries=32*len(expected),joint_errors=0,node_discrepancies=0,
                note="preassigned unique records, local order preserved, no concurrent execution")


def main():
    start=time.perf_counter()
    file=OUT/"branch_results.json"
    data=json.loads(file.read_text(encoding="utf8"))
    for k,v in data["script_hashes"].items():
        assert digest(OUT/k)==v
    verified={}
    for case in data["runs"]:
        p=bl.program(case["kind"],case["issues"],case["branches"],case["rounds"])
        assert p.digest()==case["digest"]
        reference=bl.oracle(p)
        counts=census(p,reference)
        measured=case["methods"]["proof_memo"]["counts"]
        assert counts==[measured[k] for k in ("routes","locals","outputs")]
        assert sum(counts)==measured["node_evaluations"]
        assert all(m["quality"]["joint_errors"]==m["quality"]["sibling_ids"]==0
                   for m in case["methods"].values())
        verified[p.key()]=dict(distinct=counts,total=sum(counts),queries=case["queries"])
    result=dict(source_sha256=digest(file),script_sha256=digest(Path(__file__)),
                contract="distinct explicitly realized three-stage proof records, monotone fresh event IDs, no rollback; no CPU time bound",
                census=verified,exhaustive=exhaustive(),permutations=reordered(),violations=invalidation_examples())
    result["elapsed_s"]=time.perf_counter()-start
    result["peak_working_set_mib"]=psutil.Process().memory_info().peak_wset/1048576
    (OUT/"branch_certificate.json").write_text(json.dumps(result,indent=1)+"\n",encoding="utf8")
    print({k:v for k,v in result.items() if k!="census"},flush=True)


if __name__=="__main__":
    main()
