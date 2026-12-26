"""Exploratory D1/D5 post-analysis. Exact no-revocation and migration costs.

The output is deterministic. By default recompute and compare byte-for-byte.
--write regenerates future_nesting_results.json and future_nesting_trace.jsonl.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json

import future_nesting_core as core
from future_nesting_core import ROOT, MODES, GROUPS

OUT = ROOT / "future_nesting_results.json"
TRACE = ROOT / "future_nesting_trace.jsonl"


def measure(path, sizes):
    excess = [mask.bit_count() - k for mask,k in zip(path,sizes,strict=True)]
    assert min(excess) >= 0
    lost = [(a & ~b).bit_count() for a,b in zip(path,path[1:])]
    return dict(masks=list(path), withdrawals=sum(lost), losses=lost,
                overhead=sum(excess), peak=max(excess), excess=excess, final=excess[-1])


def optimize(families, *, freeze_first=False):
    """Enumerate minimal generators at each level, NOT all feasible supersets.

    For any nested chain, choose a minimal generator contained in each keep
    set. Their prefix unions still form a feasible chain of no larger sizes.
    """
    sizes = [level[0].bit_count() for level in families]
    opts = [[m for m in level if m.bit_count() == k] for level,k in zip(families,sizes,strict=True)]
    if freeze_first:
        families = [[opts[0][0]]] + families[1:]
        opts[0] = opts[0][:1]
    canon = measure([lv[0] for lv in opts],sizes)
    best = canon
    chains = 0
    for seq in product(*opts):
        score = sum((a & ~b).bit_count() for a,b in zip(seq,seq[1:]))
        chains += (score == 0)
        if score < best["withdrawals"]:
            best = measure(seq,sizes)
    if chains:
        assert best["withdrawals"] == 0
        return dict(sizes=sizes, canonical=canon, optimal=best, nested=best,
                    min_peak=0, min_final=0, nested_optima=chains)
    tot = peak = final = None
    for seq in product(*families):
        prefix, path = 0, []
        for gen in seq:
            prefix |= gen
            path.append(prefix)
        plan = measure(path,sizes)
        key = (plan["overhead"],plan["peak"],plan["final"],path)
        if tot is None or key < tot[0]:
            tot = key,plan
        peak = min(peak,plan["peak"]) if peak is not None else plan["peak"]
        final = min(final,plan["final"]) if final is not None else plan["final"]
    assert tot[1]["overhead"] > 0 and best["withdrawals"] > 0
    return dict(sizes=sizes, canonical=canon, optimal=best, nested=tot[1],
                min_peak=peak, min_final=final, nested_optima=0)


def pair(a,b):
    ka,kb = a[0].bit_count(),b[0].bit_count()
    pa = [x for x in a if x.bit_count() == ka]
    pb = [y for y in b if y.bit_count() == kb]
    def loss(x,y):
        return (x & ~y).bit_count()
    canonical = loss(a[0],b[0])
    unavoidable = min(loss(x,y) for x in pa for y in pb)
    # Fixed earlier optimum versus best and worst among tied earlier optima.
    locked = [min((x|y).bit_count() - kb for y in b) for x in pa]
    assert (min(locked) == 0) == (unavoidable == 0)
    assert min(locked) <= unavoidable <= canonical
    return dict(canonical=canonical, unavoidable=unavoidable, fixed=locked[0],
                best=min(locked), worst=max(locked), no_pair=int(unavoidable > 0))


def summary():
    return dict(stats=Counter(), certificates=Counter(), adjacent={mode:Counter() for mode in MODES[1:]},
                hist={key:Counter() for key in ("withdrawals","overhead","peak","final","frozen_overhead")},
                levels={mode:Counter() for mode in MODES})


def record(doc, r, group, agg, examples):
    fronts, extra = core.families(doc,r,agg["certificates"])
    stats = agg["stats"]
    metric = optimize(fronts)
    fixed = optimize(fronts,freeze_first=True)
    canon, best, plan = (metric[k] for k in ("canonical","optimal","nested"))
    union = greedy = 0
    unions = []
    greedies = []
    for mask,level in zip(canon["masks"],fronts,strict=True):
        union |= mask
        greedy = min((greedy | x for x in level),key=core.order)
        unions.append(union)
        greedies.append(greedy)
    baseline = measure(unions,metric["sizes"])
    online = measure(greedies,metric["sizes"])
    assert min(online["overhead"],baseline["overhead"]) >= fixed["nested"]["overhead"]
    losses = best["withdrawals"]
    ties = [sum(x.bit_count() == lv[0].bit_count() for x in lv) for lv in fronts]
    adjacent = [pair(a,b) for a,b in zip(fronts,fronts[1:])]
    for mode,row in zip(MODES[1:],adjacent,strict=True):
        slot = agg["adjacent"][mode]
        slot.update(row)
        slot.update(changed=int(row["canonical"]>0), tie_only=int(row["canonical"]>0 and row["unavoidable"]==0),
                    fixed_cost=int(row["fixed"]>0), some_tie_cost=int(row["worst"]>0))
    for level, n, stage in zip(fronts,ties,MODES,strict=True):
        agg["levels"][stage].update(minimal=len(level), optima=n, tied=int(n>1),
                                    min_size=level[0].bit_count())
    canonical = canon["withdrawals"]
    gaps = sum(a["unavoidable"] for a in adjacent)
    assert canonical >= losses >= gaps and fixed["nested"]["overhead"] >= plan["overhead"]
    assert metric["min_final"] == 0   # Never freeze an early choice: pre-lock the final optimum.
    stats.update(records=1, editable=len(r["edits"]), canonical_turnover=int(canonical>0),
                 canonical_withdrawals=canonical, tie_only=int(canonical>0 and losses==0),
                 inevitable=int(losses>0), min_withdrawals=losses, nested_overhead=plan["overhead"],
                 adj_impossible=int(gaps>0), global_only=int(losses>0 and gaps==0),
                 global_gap=int(losses>gaps), total_adj_lower=gaps, fixed_cost=int(fixed["nested"]["overhead"]>0),
                 fixed_overhead=fixed["nested"]["overhead"], fixed_final_cost=int(fixed["min_final"]>0),
                 tied_somewhere=int(max(ties)>1), extra_witness_rows=int(bool(extra)),
                 canonical_union_overhead=baseline["overhead"], canonical_union_final=baseline["final"],
                 greedy_overhead=online["overhead"], greedy_final=online["final"],
                 greedy_cost=int(online["overhead"]>0),
                 best_after_first_gap=int(fixed["nested"]["overhead"]>plan["overhead"]),
                 greedy_gap=int(online["overhead"]>fixed["nested"]["overhead"]),
                 offline_peak_largest=0)
    stats["offline_peak_largest"] = max(stats["offline_peak_largest"],plan["peak"])
    for key,num in (("withdrawals",losses), ("overhead",plan["overhead"]), ("peak",metric["min_peak"]),
                    ("final",metric["min_final"]), ("frozen_overhead",fixed["nested"]["overhead"])):
        agg["hist"][key][str(num)] += 1
    code = "hard" if losses else "tie" if canonical else "nested"
    n = len(r["edits"])
    positions = [e[4] for e in r["edits"]]
    if code != "nested":
        sample = dict(group=group, id=r["id"], editable=n, chars=len(doc["theory"]), positions=positions,
                      theory=doc["theory"], edits=r["edits"], minimal=fronts, extra=extra,
                      metrics=metric, frozen=fixed, clauses=r["rows"], questions={k:a["question"]
                      for k,a in doc["questions"].items()})
        for tag in (code,code+"_"+group,"global" if losses and not gaps else "",
                    "costly" if plan["overhead"] > 1 else ""):
            if not tag:
                continue
            for name,fields in (("fewest",("editable","chars","group","id")),
                                ("shortest",("chars","editable","group","id"))):
                key = tag+"_"+name
                if key not in examples or tuple(sample[k] for k in fields) < tuple(examples[key][k] for k in fields):
                    examples[key] = sample
    return dict(group=group,id=r["id"],n=n,positions=positions,fronts=fronts,extra=extra,category=code,
                canonical=canon["masks"], optimal=best["masks"], nested=plan["masks"], fixed=fixed["nested"]["masks"],
                sizes=metric["sizes"], withdraw=losses, overhead=plan["overhead"],peak=metric["min_peak"],
                frozen_final=fixed["min_final"],nested_optima=metric["nested_optima"])


def analyze(write):
    p = core.configure()
    details = {group:summary() for group in GROUPS}
    samples = {}
    h = sha256()
    with TRACE.open("wb" if write else "rb") as stream:
        for i,(group,doc,r) in enumerate(core.dossiers()):
            line = record(doc,r,group,details[group],samples)
            data = (json.dumps(line,separators=(",",":"))+"\n").encode()
            h.update(data)
            if write:
                stream.write(data)
            else:
                assert stream.readline() == data,(group,r["id"])
            if i % 100 == 0:
                core.guard(p)
        if not write:
            assert not stream.read(1)
    assert {g:obj["stats"]["records"] for g,obj in details.items()} == GROUPS
    result = dict(sources={path.name:val for path,val in core.PINS.items()}, trace=h.hexdigest(),
                  code={name:core.v.digest(ROOT/name) for name in ("future_nesting_core.py","future_nesting_study.py")},
                  modes=MODES, groups=details, examples=samples)
    raw = (json.dumps(result,ensure_ascii=False,sort_keys=True,indent=1)+"\n").encode()
    if write:
        OUT.write_bytes(raw)
    assert OUT.read_bytes() == raw
    for k,r in details.items():
        print(k,dict(r["stats"]),dict(r["certificates"]))
        print("hist", r["hist"])
    for name,ex in samples.items():
        print(name,ex["id"],ex["editable"],ex["chars"])
    print("PASS",h.hexdigest(), "peak MiB", core.guard(p))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    analyze(ap.parse_args().write)
