"""Reproduce the 50-paper diagnostic from released scores. Never read pending answers."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import argparse, json
import audit_same50 as same
import audit_split50 as split

D = Path(__file__).resolve().parent
A = D / "拆票复算程序1"
B = D / "同源复算程序1"
OUT = D / "分组与配对复核.json"
load = same.load
eq = split.match


def receipts(folder, program, verifier, names):
    r = load(folder / "run.json")
    target = folder / "output"
    v = load(target / "receipt.json")
    assert r["endpoint"] == "https://opencode.ai/inference/go/v1"
    assert (r["model"], r["provider"]) == ("deepseek-v4.1-flash", "opencode-free")
    assert not r["exit"] and not r.get("aborted") and not r.get("issue")
    assert v["exit"] == 0 and not v.get("aborted") and not v["extra"]
    assert v["source_ok"] and v["input_ok"] and v["inputs"] == r["verify_inputs"]
    assert v["run_sha"] == same.digest(folder / "run.json")
    assert v["code"] == same.digest(folder / program) == r["outputs"][program]
    assert v["verifier"] == same.digest(D / verifier) == r["files"][verifier]
    assert r["files"]["task.txt"] == same.digest(folder / "task.txt")
    assert v["outputs"] == {n:same.digest(target / n) for n in names}
    return {"run":v["run_sha"],"receipt":same.digest(target / "receipt.json"),"verifier":v["verifier"]}


def check_summary(x, external):
    expected = {"sha256":x["sha256"], "totals":{}}
    for g, ms in x["totals"].items():
        group = expected["totals"][g] = {}
        for name, s in ms.items():
            out = group[name] = {k:s[k] for k in ("paragraphs","partition","exact","papers_renamable")}
            for subset in ("all","safe"):
                out[subset] = {k:s[subset][k] for k in ("counts","expected_same")}
    eq(external, expected, "summary.json")
    return sum(map(len, expected["totals"].values()))


def repeat_reader():
    repeat = load(D / "全文同源复算/repeat.json")
    reader = load(D / "盲读位置.json")
    truth = load(D / "answers.json")
    assert repeat.keys() == reader.keys() == truth.keys()
    tally = Counter()
    for doc, lines in repeat.items():
        slots = truth[doc]["slots"]
        picks = [z["choice"] for z in reader[doc]]
        assert len(slots)==len(picks)
        ok = [p==s["j"] for p,s in zip(picks,slots,strict=True)]
        for i,j,ref,safe,both,*_ in lines:
            assert both is (ok[i] and ok[j])
            tally["pairs"] += 1
            tally["both"] += int(both)
            tally["same_decision_right"] += int(ref==(picks[i]==picks[j]))
    return dict(tally)


def breakdown(item):
    v = item["all"]
    hits = [sum(v["counts"][j][j][i] for j in (0,1)) for i in range(3)]
    assert sum(hits) == v["relation_correct"]
    return dict(sites_correct=item["correct_sites"], near_ties=item["near_tied_sites"],
                relation_by_hits=hits, paragraph_partition=item["partition"],
                exact=item["exact"], all_local_not_global=item["papers_all_local_not_global"],
                globally_renamable=item["papers_renamable"],
                subsets={k:dict(pairs=item[k]["denominator"]["pairs"],
                                same_right=item[k]["relation_correct"],
                                constant_diff=item[k]["always_different_correct"],
                                constant_same=item[k]["always_same_correct"],
                                permute={a:round(float(Fraction(b)),5)
                                         for a,b in item[k]["expected_correct"].items()})
                         for k in ("all","safe")})


def joint():
    prov = [receipts(A, "split.py", "audit_split50.py", ["pairs.json","blocks.json","test.json"]),
            receipts(B, "identity.py", "audit_same50.py", ["rows.json","groups.json","summary.json"])]
    split_out = split.run(argparse.Namespace(check=A/"output", inputs=None))
    # Compare serialized records, not Python-only Counter/defaultdict subclasses.
    x = json.loads(json.dumps(same.audit(B/"output"),allow_nan=False))
    eq(x,load(B/"独立复核.json"),"independent")
    assert x["ok"] and x["sha256"] == split_out["test"]["sha256"]
    checked = check_summary(x,load(B/"output/summary.json"))
    rows=load(A/"output/pairs.json")
    pairkeys={(r["group"],r["doc"],r["i"],r["j"]) for r in rows}
    other={(r["group"],r["doc"],i,j) for r in load(B/"output/groups.json") if r["method"]=="T"
           for i,j,safe,ref,*_ in r["pairs"] if safe and not ref}
    assert pairkeys==other and len(rows)==len(pairkeys)
    counts=Counter()
    lost=[]
    for row in rows:
        if row["group"]!="new":
            continue
        s=row["sign"]
        counts["".join("-0+"[s[m]+1] for m in ("T","Tqwen12"))]+=1
        if all(s[m]<0 for m in split.TEXT+split.Q):
            lost.append([row[k] for k in ("doc","p","i","j","a","b")])
    failures=[r for r in split_out["blocks"] if r["status"]=="conflict"]
    return dict(sha256=prov, same_summary_methods=checked, rows=x["row_records"],
                paragraphs=x["paragraph_records"], repeat_verified=repeat_reader(),
                split=split_out["test"], external_max_diff=load(A/"output/test.json")["max_diff"],
                denominators=x["denominators"], summaries={g:{m:breakdown(v) for m,v in ms.items()}
                    for g,ms in x["totals"].items()}, new_T_to_Tqwen12=dict(counts),
                all_six_reverse=lost, conflicts=failures,
                excludes="equality, address and score checks only; no semantics or unseen evaluation")


if __name__=="__main__":
    assert __debug__
    cli=argparse.ArgumentParser()
    cli.add_argument("--make",action="store_true",help="create once; otherwise check")
    opt=cli.parse_args()
    report=joint()
    if opt.make:
        with OUT.open("x",encoding="utf8") as f:
            json.dump(report,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    eq(load(OUT),report,"joint")
    print("OK",report["rows"],report["paragraphs"],report["same_summary_methods"],
          report["repeat_verified"],report["new_T_to_Tqwen12"],report["split"]["max_diff"])
