"""Independent combinatorial verification, with reuse of the official Horn checker.

No import of the optimization program. Recheck completeness by a branching
decision procedure, and costs by a layered shortest-path dynamic program.
"""
from collections import Counter
from itertools import combinations,accumulate
from operator import or_
import json
import sys

from future_nesting_core import configure,guard,dossiers,ROOT,MODES,GROUPS
import future_verify as ref
import future_interval_audit as check

TRACE = ROOT / "future_nesting_trace.jsonl"
OUTPUT = ROOT / "future_nesting_audit.json"
PROBES = {
    ("D1_delete","AttNeg-OWA-D1-2051"):[35,47],
    ("D1_delete","AttNeg-OWA-D1-2964"):[2,25,94],
    ("D1_all","RelNeg-OWA-D1-1515"):[59,61,66],
    ("D1_all","AttNeg-OWA-D1-966"):[73,78,80],
}


def complete(edges, masks, stats):
    """Search for a transversal containing none of the provided masks."""
    assert masks and len(set(masks)) == len(masks)
    for x in masks:
        assert all(x & edge for edge in edges)
        # Every selected coordinate needs a witness hit only there.
        assert all(any(x & edge == bit for edge in edges) for bit in ref.bitset(x))
    forced = sum(e for e in edges if e.bit_count() == 1)
    seen = set()
    def walk(partial):
        if partial in seen:
            return
        seen.add(partial)
        if any(m & partial == m for m in masks):
            return
        missed = [e for e in edges if not partial & e]
        assert missed, ("uncovered solution",partial,masks)
        for b in ref.bitset(min(missed,key=lambda e:(e.bit_count(),e))):
            walk(partial|b)
    walk(forced)
    stats["branches"] += len(seen)


def upper_lower(doc, raw, trace, stats):
    o = ref.Oracle(doc,raw["edits"],raw["split"])
    assert o.valid
    obs = check.question_bits(doc,o)
    edges = set()
    assert all(md in MODES for md,_,_ in trace["extra"])
    assert trace["positions"] == [e[4] for e in raw["edits"]]
    assert trace["n"] == o.n
    for j,mode in enumerate(MODES):
        z = raw["rows"][mode]
        prior = set(z["cuts"])
        assert len(prior) == len(z["cuts"])
        for e in prior:
            witness = z.get("inputs",{}).get(str(e),[])
            if mode == "given":
                assert not witness and (ref.close(ref.instantiate(o.program,e)) ^ o.original[0]) & obs
            else:
                if mode == "one":
                    assert len(witness) <= 1
                o.replay(mode if mode != "one" else "compatible",e,witness)
            stats["original_lower"] += 1
        edges.update(prior)
        for md,e,seed in trace["extra"]:
            if md != mode:
                continue
            assert 0 < e < 1 << o.n and not seed >> (2*len(o.ids))
            if mode in ("given","atoms"):
                assert seed == 0
            if mode in ("one","compatible"):
                assert ref.consistent(o.reference(seed),o.positive)
            if mode == "one":
                assert seed.bit_count() <= 1
            diff = o.reference(seed) ^ ref.close(ref.instantiate(o.program,e),seed)
            assert diff & (obs if mode == "given" else -1)
            edges.add(e)
            stats["extra_lower"] += 1
        masks = trace["fronts"][j]
        assert masks == sorted(masks,key=lambda x:(x.bit_count(),x))
        assert masks[0] == trace["canonical"][j] == z["keep"]
        complete(edges,masks,stats)
        for keep in masks:
            assert 0 <= keep < 1 << o.n
            check.certify(o,mode,keep,obs)
            stats["upper"] += 1
    return o,obs


def migration(opt):
    cost = {x:0 for x in opt[0]}
    ways = {x:1 for x in opt[0]}
    for layer in opt[1:]:
        cost = {x:min(k+(old & ~x).bit_count() for old,k in cost.items()) for x in layer}
        ways = {x:sum(k for old,k in ways.items() if old & ~x == 0) for x in layer}
    return min(cost.values()),sum(ways.values())


def irrevocable(levels, sizes, fixed, cap=None):
    """For each ending mask keep its best total and peak, independently."""
    states = {0:(0,0)}
    for i,(lv,k) in enumerate(zip(levels,sizes,strict=True)):
        choices = lv[:1] if i == 0 and fixed else lv
        target = {}
        for base,(total,peak) in states.items():
            for m in choices:
                nxt = base | m
                extra = nxt.bit_count() - k
                assert extra >= 0
                if cap is not None and extra > cap:
                    continue
                a,b = target.get(nxt,(1000,1000))
                target[nxt] = min(a,total+extra),min(b,max(peak,extra))
        states = target
    return min(x for x,y in states.values()),min(y for x,y in states.values()),min(
        m.bit_count()-sizes[-1] for m in states)


def check_plan(t,agg):
    levels = t["fronts"]
    sizes = [min(x.bit_count() for x in layer) for layer in levels]
    assert sizes == t["sizes"] == sorted(sizes)
    opts = [[m for m in layer if m.bit_count() == k] for layer,k in zip(levels,sizes,strict=True)]
    lost,ways = migration(opts)
    assert lost == t["withdraw"] and ways == t["nested_optima"]
    total,peak,final = irrevocable(levels,sizes,False)
    fee,_,last = irrevocable(levels,sizes,True)
    capped,_,_ = irrevocable(levels,sizes,False,cap=1)
    assert capped >= total
    assert final == 0 and total == t["overhead"] and peak == t["peak"] and last == t["frozen_final"]
    assert (total == 0) == (ways > 0) == (lost == 0)
    for name in ("canonical","optimal","nested","fixed"):
        path = t[name]
        assert all(any(g & ~x == 0 for g in layer) for x,layer in zip(path,levels,strict=True))
        gap = sum(x.bit_count()-k for x,k in zip(path,sizes,strict=True))
        changes = sum((a & ~b).bit_count() for a,b in zip(path,path[1:]))
        if name == "canonical":
            assert not gap
            raw = changes
        elif name == "optimal":
            assert changes == lost and not gap
        elif name == "nested":
            assert not changes and gap == total
        else:
            assert not changes and gap == fee and path[0] == t["canonical"][0]
    assert t["category"] == ("hard" if lost else "tie" if raw else "nested")
    united = list(accumulate(t["canonical"],or_))
    greedy = []
    current = 0
    for layer in levels:
        _,current = min(((current | m).bit_count(),current | m) for m in layer)
        greedy.append(current)
    greedy_cost = sum(x.bit_count() for x in greedy) - sum(sizes)
    union_cost = sum(x.bit_count() for x in united) - sum(sizes)
    agg.update(canonical_union_overhead=union_cost, canonical_union_final=united[-1].bit_count()-sizes[-1],
               greedy_overhead=greedy_cost,greedy_final=greedy[-1].bit_count()-sizes[-1],
               greedy_cost=int(greedy_cost>0),best_after_first_gap=int(fee>total),greedy_gap=int(greedy_cost>fee))
    agg["offline_peak_largest"] = max(agg["offline_peak_largest"],
                                     max(x.bit_count()-k for x,k in zip(t["nested"],sizes)))
    blocked = [(i,j) for i,j in combinations(range(5),2)
               if not any(a & ~b == 0 for a in opts[i] for b in opts[j])]
    adjacent = [(i,j) for i,j in blocked if j == i+1]
    agg.update(records=1, canonical_turnover=int(raw>0), tie_only=int(raw>0 and not lost),
               inevitable=int(lost>0), min_withdrawals=lost, nested_overhead=total,
               global_only=int(lost>0 and not adjacent), fixed_cost=int(fee>0),
               fixed_overhead=fee, fixed_final_cost=int(last>0), peak_loss=int(peak>0))
    return blocked, capped


def direct(doc,raw,t,o,observe,positions):
    """Scalar single-world comparison on a restricted set of positions.
    Also physically edit the English and parse the result from scratch.
    """
    import proofext_logic as eng
    index = [t["positions"].index(p) for p in positions]
    full = (1 << len(index))-1
    def sub(m):
        return [p for j,p in enumerate(positions) if m>>j&1]
    def names(bits):
        return [[s,p,a,sign] for (s,p,a),k in o.ids.items() for i,sign in enumerate("+-")
                if bits >> (2*k+i) & 1]
    tables = []
    valid_single = [0]+[1<<j for j in range(2*len(o.ids))
                          if ref.consistent(o.reference(1<<j),o.positive)]
    for w in range(full+1):
        edits = sum(1<<b for j,b in enumerate(index) if w>>j&1)
        text = doc["theory"]
        for i in reversed(range(len(raw["edits"]))):
            if not edits>>i&1:
                continue
            _,_,_,at,_,op = raw["edits"][i]
            if op == "-":
                assert text[at:at+4] == " not"
                text = text[:at]+text[at+4:]
            else:
                text = text[:at]+" not"+text[at:]
        clauses,_ = eng.parse_theory(text)
        program = ref.instantiate(o.program,edits)
        domain = eng.domain_of(clauses)
        gold = [(sorted(names(body)),names(head)[0]) for body,head in program]
        parsed = [(sorted(map(list,e.body)),list(e.head)) for source,(body,head) in clauses.items()
                  for e in eng.instances(source,body,head,domain)]
        assert sorted(gold) == sorted(parsed)
        body_inputs = sorted({0} | {b for b,h in program+o.p},key=lambda z:(z.bit_count(),z))
        cases = {}
        for mode in MODES:
            if mode in ("given","atoms"):
                seeds = [0]
            elif mode == "one":
                seeds = valid_single
            else:
                seeds = body_inputs
            cases[mode] = None
            for seed in seeds:
                before = o.reference(seed)
                if mode == "compatible" and not ref.consistent(before,o.positive):
                    continue
                after = ref.close(program,seed)
                changed = (before ^ after) & (observe if mode == "given" else -1)
                if changed:
                    cases[mode] = dict(input=names(seed),gained=names(after&changed),lost=names(before&changed))
                    break
        tables.append(dict(positions=sub(w),outcomes=cases))
    fronts = {}
    for i,mode in enumerate(MODES):
        safe = [m for m in range(full+1) if all(x & m or not entry["outcomes"][mode]
                                               for x,entry in enumerate(tables))]
        minimal = [m for m in safe if not any(u!=m and u&m==u for u in safe)]
        projected = [sum(1<<j for j,b in enumerate(index) if value>>b&1) for value in t["fronts"][i]]
        assert all((m in safe) == any((p&m)==p for p in projected) for m in range(full+1))
        fronts[mode] = [sub(m) for m in minimal]
    return dict(id=t["id"], group=t["group"], position_scope=positions,
                minimal=fronts, worlds=tables)


def main():
    p = configure()
    summary = json.loads((ROOT/"future_nesting_results.json").read_bytes())
    assert summary["trace"] == ref.digest(TRACE)
    stats = Counter()
    counts = {g:Counter() for g in GROUPS}
    probes = []
    ids = set()
    checks = []
    active = Counter()
    for i,((g,doc,r),t) in enumerate(zip(dossiers(),ref.records(TRACE),strict=True)):
        assert g == t["group"] and doc["id"] == t["id"]
        o,obs = upper_lower(doc,r,t,stats)
        blocked, capped = check_plan(t,counts[g])
        stats["cap_one_total"] += capped
        stats["cap_one_tradeoffs"] += int(capped > t["overhead"])
        if t["category"] == "hard":
            ids.add(t["id"])
            checks.append(dict(id=t["id"],group=g,n=t["n"],chars=len(doc["theory"]),
                               blocked=blocked,overhead=t["overhead"],cap_one=capped,withdrawals=t["withdraw"]))
            for j,k in blocked:
                active[MODES[j]+"-"+MODES[k]] += 1
        if (g,t["id"]) in PROBES:
            probes.append(direct(doc,r,t,o,obs,PROBES[g,t["id"]]))
        if i%100 == 0:
            guard(p)
    for g,values in counts.items():
        for key,z in values.items():
            if key != "peak_loss":
                assert summary["groups"][g]["stats"][key] == z
    assert len(probes) == len(PROBES)
    result = dict(stats=stats, groups=counts, hard_records=checks, hard_unique_ids=len(ids),
                  blocked_pairs=active, restricted=probes, trace=ref.digest(TRACE),
                  code=ref.digest(ROOT/"future_nesting_verify.py"))
    raw = (json.dumps(result,ensure_ascii=False,indent=1,sort_keys=True)+"\n").encode()
    if "--write" in sys.argv:
        OUTPUT.write_bytes(raw)
    assert OUTPUT.read_bytes() == raw
    print("PASS",stats,"records",len(checks),"distinct",len(ids),"peak MiB",guard(p))
    print(active)
    for q in probes:
        print(q["id"],q["minimal"])


if __name__ == "__main__":
    main()
