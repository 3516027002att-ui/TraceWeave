"""Recheck stored counts, graph provenance, timings, and memory samples."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import json
import temstress_cases as cs
import temstress_main as main
import temstress_sweep as study

def read(name):
    return json.loads((main.BASE/("temstress_"+name+".json")).read_text(encoding="utf8"))

def check():
    main.verify_config()
    x=read("results")
    y=read("sweep_results")
    a=read("sweep_lock")
    assert a["sha256"][:2]==study.setup()["sha256"][:2]
    assert x["config_hash"]==sha256(main.LOCK.read_bytes()).hexdigest()
    assert y["sha256"]==sha256(study.LOCK.read_bytes()).hexdigest()
    assert x["oracle"]["world_prefixes"]==31489
    assert len(x['measurements'])==len(y["exact_peaks"])==76
    assert len(y["matched"])==72 and len(y["fine"])==20
    assert len(x["rss_fresh"])==36
    for z,p in zip(x['measurements'],y['exact_peaks']):
        kind,k,m=z["kind"],z["k"],z["metrics"]
        assert (p['kind'],p['k'])==(kind,k)
        assert tuple(m[field] for field in cs.FIELDS)==cs.formula(kind,k)
        assert p['final']==m['final_s']+m['final_p']
        assert max(m['peak_s'],m['peak_p'])<=p['joint_peak']<=m['peak_s']+m['peak_p']
        for mode,times in z['timing']['us'].items():
            assert len(times['samples'])==z['timing']['rounds']
            assert times['median']==median(times['samples'])
        if k==cs.SIZES[kind][-1]:
            print(kind,k,m["attempts"],p["joint_peak"],m["all_p"],m["final_p"],
                  [round(z["timing"]["us"][algo+"/"+mode]["median"]/1000,4)
                   for mode in main.MODES for algo in main.ALGS])
    for z in y['matched']:
        assert z['attempts']==z['state_changes']==z['n']
        assert z['goal_pairs']==z['k']**2
        assert z['joint_peak']==z['n']+2*z['k']**2-3*z['k']
    for z in y['matched']+y['fine']:
        samples=z["samples"]
        ratios=[s/p for s,p in zip(samples['sparse'],samples['warm_packed'])]
        assert len(ratios)==13 and median(ratios)==z["median_ratio"]
    peaks=[z["end"]["peak"] for z in x["rss_fresh"]]
    assert max(peaks+[x["parent_mem"]["peak"],y["memory"]["peak"]])<180*2**20
    assert read("resource")["exit"]==read("sweep_resource")["exit"]==0
    print("largest individual child MiB",max(peaks)/2**20)
    print("Raw measurements match the primary file pinned in exploratory sweep",a["sha256"]==study.setup()["sha256"])
    print("Checks passed.")
if __name__=="__main__":check()
