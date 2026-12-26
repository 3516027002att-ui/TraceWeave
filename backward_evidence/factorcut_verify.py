"""Validate all original result digests, count denoms, timing summaries and budgets."""
from hashlib import sha256
from statistics import median
import json
import factorcut_main as m
import factorcut_adaptive_eval as a

def read(name):
    return json.loads((m.BASE/("factorcut_"+name+".json")).read_text(encoding='utf8'))
def main():
    m.verify()
    orig=read("results")
    follow=read("adaptive_results")
    assert orig["hash"]==sha256(m.LOCK.read_bytes()).hexdigest()
    assert follow["hash"]==sha256(a.LOCK.read_bytes()).hexdigest()
    orig_plan=read("adaptive_lock")
    fresh=a.setup()
    stamp=orig_plan['hashes'].pop('factorcut_results.json')
    current=fresh["hashes"].pop('factorcut_results.json')
    assert orig_plan==fresh
    print("Original benchmark hash preserved",stamp==current)
    q=orig["independent"]
    assert (q["antichains"],q["pairwise_algebra_checks"],q["world_prefixes"],q["theories"])==(113,76614,153662,4804)
    assert len(orig["synthetic"])==30
    assert len(orig["fresh"])==30
    assert len(follow["synthetic"])==8
    assert (follow["algebra"],follow["random"]["world_prefixes"])==(153228,25498)
    real=orig["real"]
    assert (real["totals"]["theories"],real["totals"]["event"],real["totals"]["final_heads"])==(948,22962,18781)
    for k,v in real["median_ms"].items():
        assert v==median(x[k] for x in real["times_ns"])/1e6
    assert follow["real"]["counts"]["history_events"]==real["totals"]["event"]
    for c in orig["synthetic"]:
        for t in c["call"].values():
            assert t["us_median"]==median(t["samples"])
        for t in c["queries"].values():
            assert t["ns_median"]==median(t["samples"])
        kind,k=c["kind"],c["k"]
        x=c["counts"]
        if kind=="twin":assert x["final_pairs"]==k*k and x["physical_row_entries"]==k
        if kind=="tail":assert x["final_pairs"]==k*k*(1+k//2) and x["physical_row_entries"]==k
        if kind=="rescue":assert x["final_pairs"]==0 and x["pair_intervals"]==k*k*(1+k//2)
        if kind=="ladder":assert x["final_pairs"]==x["physical_row_entries"]==k+k*(k+1)//2-1
    peak=max([orig["parent_mem"]["peak"],follow["memory"]["peak"]]+[z["end"]["peak"] for z in orig["fresh"]])
    assert peak<150*2**20
    assert read("resource")["exit"]==read("adaptive_resource")["exit"]==0
    print("Peak process working set",round(peak/2**20,2),"MiB")
    print("PASS")
if __name__=="__main__":main()
