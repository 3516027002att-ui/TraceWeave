from pathlib import Path
from hashlib import sha256
from collections import Counter
from statistics import median
import json
BASE=Path(__file__).resolve().parent
def read(key):
    return json.loads((BASE/("retain_"+key+".json")).read_text(encoding="utf8"))
def digest(p):return sha256((BASE/p).read_bytes()).hexdigest()
def folders(z,typ,n):
    return sum((Counter(s[typ][n]) for s in z["schemas"].values() if typ in s),Counter())
def check():
    from retain_plan import plan
    a,g,b=read("results"),read("gate_results"),read("budget_results")
    assert a["failures"]==[]
    locked=read("frozen")
    locked.pop("utc")
    assert locked==plan()
    for kind,reported in [("eval_lock",a),("gate_lock",g),("budget_lock",b)]:
        plan_json=read(kind)
        h=plan_json.get("sha256",plan_json)
        assert all(digest(p)==sha for p,sha in h.items())
        if kind=="eval_lock":assert reported["fingerprints"]==h
        else:assert reported["lock"]==digest("retain_"+kind+".json")
    def ma(name):return folders(a,"by_method",name)
    def mg(name):return folders(g,"by",name)
    def mb(k):return folders(b,"stats",str(k))
    totals=sum((Counter(s["totals"]) for s in a["schemas"].values()),Counter())
    assert (totals['answers_verified'],totals['verified_wire_pairs'],totals['rejected'])==(12288,22240,256)
    assert ma('q00/point')["ambiguous"]==576
    assert ma('q00/joint')["missing_source"]==384
    assert ma('q00/path')["missing_trace"]==0
    for n in a["schemas"]["0"]["costs"]:
        assert ma(n+"/joint")["ambiguous"]==ma(n+"/path")["ambiguous"]==0
        assert ma(n+"/joint")["char_n"]==ma(n+"/joint")["tok_n"]
        assert ma(n+"/joint")["native_frame"]==ma(n+"/joint")["utf8_frame"]
    cost=lambda name:folders(a,"costs",name)
    assert tuple(cost('repeat_16')[k]//768 for k in ("independent_cube_checks","cube_checks"))==(512,32)
    assert tuple(cost('mixed_16')[k]//768 for k in ("independent_cube_checks","cube_checks"))==(148,96)
    assert sum(ma(f'q{j:02}/point')["ambiguous"] for j in range(16))==3264
    d=mg("pairs")
    assert (d["bound"],d["witness"],d["fallback"],d["rows"])==(29952,39072,23136,92160)
    assert d["bound"]+d["witness"]+d["fallback"]==d["rows"]
    assert (d["path_atoms"],d["atoms"],d["extra_path"])==(341376,330816,8640)
    assert (d['full_symbolic_cubes'],d['inspected_cubes'],d['singleton_probes'])==(1665024,332160,190592)
    assert mg("q00")["ambiguous_trace"]==0
    for k in range(9):
        d=mb(k)
        assert d["rows"]==92160==sum(d[j] for j in ("floor","fit","witness","search","full","residual"))
        assert d["path_fits"]+d["saved_by_search"]==d["feasible"]
    assert tuple(mb(4)[k] for k in ("floor","path_fits","saved_by_search","feasible","search"))==(22272,62976,2496,65472,1632)
    for p in ("resource","gate_resource","budget_resource"):
        assert read(p)["exit"]==0
    print("All content-addressed source locks, validation totals and denominators OK.")
    print("q-pairs gate times (us)",{k:round(median(v['samples']),3) for k,v in g["timings"]["pairs"].items()})
    t=b["schemas"]["0"]["timings"]["4"]
    print("budget-4 times (us)",{k:round(median(v['samples']),3) for k,v in t.items()})
    print("break-even if using full lookup",round(b['schemas']['0']['build_ns']/1000/(t['budget']['us']-t['precomputed']['us'])))
    print("Supported parser and tokenizer averages (us)",totals["parse_ns"]/1000/768-a["schemas"]["3"]["totals"]["parse_ns"]/1000/768,totals["tokenization_ns"]/1000/768)
    for p in ("results","gate_results","budget_results"):
        print(p,digest("retain_"+p+".json"))
if __name__=="__main__":check()
