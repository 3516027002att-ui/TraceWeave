"""Pre-opening diagnostic. Does not read raw submissions. No inferred successes."""
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
from itertools import product
from datetime import datetime,timezone
import json,sys

D=Path(__file__).resolve().parent
SPEC="缺交与可判范围.md"
BEFORE="缺交诊断前.json"
OUTPUT="缺交诊断.json"
SOURCES=[SPEC,"paired_visibility.py","阅读前.json","计分细则.md","核验键.json","recount.py","数字检索.json"]
MODES=("full","short")
TRACKS=("free","located")
SEALS=("阅读前.json","free收件.json","located收件.json","开答前.json")
TIERS=("both","full_only","unknown")
KINDS=("H","D","R")
EXPECT={"H":[3,32,0],"D":[24,8,0],"R":[16,19,3]}


def read(name):
    return json.loads((D/name).read_bytes())


def digest(name):
    with (D/name).open("rb") as f:
        return sha256(f.read()).hexdigest()


def write(name,data):
    with (D/name).open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def tier(x,y):
    assert x in "YNU" and y in (x,"U")
    return "unknown" if x=="U" else "full_only" if y=="U" else "both"


def prior():
    seal=read("阅读前.json")["files"]
    assert all(digest(k)==seal[k] for k in ("核验键.json","计分细则.md","数字检索.json"))
    x={}
    for code,items in read("核验键.json").items():
        for q in items:
            a,b=(q["ref"][k] for k in MODES)
            key=code+"-"+q["id"]
            assert key not in x
            x[key]=[q["kind"],tier(a,b),a,b]
    assert len(x)==105
    c=Counter((k,t) for k,t,_,_ in x.values())
    counts={k:[c[k,t] for t in TIERS]for k in KINDS}
    assert counts==EXPECT
    return {"input":{n:digest(n) for n in SOURCES},"joint":counts,"map":x}


def freeze():
    assert not any((D/f).exists() for f in ("开答前.json","原计分.json","独立复算.json"))
    write(BEFORE,{"when":datetime.now(timezone.utc).isoformat(),"plan":prior()})
    print("locked",read(BEFORE)["plan"]["joint"])


def metric(rows):
    # Denominator remains question pairs. No-file is the only released constraint.
    tab={}
    for j,name in enumerate(MODES):
        one=[v[j] for v in rows]
        can=lambda r:r["expected"]!="U"
        missing=lambda r:r["choice"]=="no_file"
        for r in one:
            assert not r["recovered"] or (r["expected"]==r["orig"]==r["choice"]!="U"
                    and r["fields"] and r["visible"] and r["reported"])
        c=sum(map(can,one))
        v=sum(r["recovered"] for r in one)
        m=sum(can(r) and missing(r) for r in one)
        assert 0<=v<=v+m<=c<=len(one)
        tab[name]={"C":c,"V":v,"L":c-v,"M":m,
                   "missing":sum(map(missing,one)),"omitted":sum(r["choice"]=="omitted" for r in one),
                   "choices":dict(Counter(r["choice"] for r in one)),
                   "errors":dict(Counter(r["error"] for r in one)),
                   **{k:sum(r[k] for r in one)for k in
                       ("original","visible","reported","valid","locations","fields","overclaim","abstained","supported")}}
    a,b=tab.values()
    dif={k:a[k]-b[k] for k in ("C","V","L")}
    assert dif["V"]==dif["C"]-dif["L"]
    lo,hi=dif["V"]-b["M"],dif["V"]+a["M"]
    paired=Counter(("neither","short","full","both")[2*r["recovered"]+s["recovered"]] for r,s in rows)
    assert paired["full"]-paired["short"]==dif["V"]
    return dict(n=len(rows),**tab,delta=dif,relaxed=[lo,hi],paired=dict(paired))


def summarize(pairs):
    keep=[p for p in pairs if all(x["choice"]!="no_file" for x in p)]
    def subset(rows):
        out=metric(rows)
        by_tier={k:metric([z for z in rows if z[0]["tier"]==k])for k in TIERS}
        assert out["delta"]["V"]==by_tier["both"]["delta"]["V"]+by_tier["full_only"]["full"]["V"]
        assert out["delta"]["C"]==by_tier["full_only"]["n"]
        by_dir={k:metric([z for z in rows if z[0]["orig"]==k]) for k in "YNU"}
        return dict(total=out,by_tier=by_tier,by_direction=by_dir)
    return dict(fixed=subset(pairs),files=subset(keep))


def paired_task(rows,unknowns):
    cells=Counter()
    why=Counter()
    cases=[]
    for f,l in rows:
        assert f["expected"]==l["expected"] and f["id"]==l["id"] and f["code"]==l["code"]
        state=("neither","located","free","both")[2*f["recovered"]+l["recovered"]]
        cells[state]+=1
        if state!="located":
            continue
        key=f["code"],f["id"],f["which"]
        if f["choice"]=="no_file":
            reason="missing"
        elif f["choice"]=="omitted":
            reason="unmatched_quoted_number" if unknowns[key]["quoted_number"] else "unmatched_other"
        elif not f["matches"]:
            reason="no_parsed_item"
        elif f["choice"]!=f["orig"]:
            reason="different_or_unresolved"
        else:
            reason="evidence_or_format"
        why[reason]+=1
        cases.append([*key,reason])
    assert sum(cells.values())==len(rows) and sum(why.values())==cells["located"]
    return dict(n=len(rows),cells=dict(cells),located_only=dict(why),cases=cases)


def numbers():
    base=read("数字检索.json")
    assert len(base)==70
    out={}
    for mode in MODES:
        sub=[r for r in base if r["mode"]==mode]
        assert len(sub)==35
        out[mode]={method:{k:sum(r[method]==r[k] for r in sub) for k in ("orig","expected")}
                    for method in ("literal","cautious","unknown")}
    return out


def after():
    record=read(BEFORE)
    assert record["plan"]==prior()
    assert all((D/f).is_file()for f in (*SEALS,"独立复算.json","原计分.json"))
    assert record["when"]<read("开答前.json")["when"]
    # No submission paths read here. The original independent audit checks them.
    rec=read("独立复算.json")
    assert not rec["differences"] and all(digest(n)==rec["digests"][n] for n in (*SEALS,"原计分.json"))
    idx={}
    for r in rec["rows"]:
        q=r["code"]+"-"+r["id"]
        kind,t,x,y=record["plan"]["map"][q]
        assert r["kind"]==kind and r["tier"]==t and r["orig"]==x
        assert r["expected"]==(x if r["which"]=="full" else y)
        k=(r["phase"],r["code"],r["id"],r["which"])
        assert k not in idx
        idx[k]=r
    assert len(idx)==280
    def pairs(phase,kind):
        return [(x,idx[p,c,i,"short"]) for (p,c,i,m),x in idx.items()
                if m=="full" and phase==p and (kind=="all" or kind==x["kind"])]
    results={}
    for phase in TRACKS:
        for kind in (("H",) if phase=="free" else (*KINDS,"all")):
            data=pairs(phase,kind)
            assert len(data)==(105 if kind=="all" else sum(EXPECT[kind]))
            sets={"all":data}
            for row in data:
                sets.setdefault(row[0]["code"],[]).append(row)
            results[phase+"_"+kind]={k:summarize(rows)for k,rows in sets.items()}
    misses={(w["code"],w["id"],w["which"]):w for w in rec["free_missed"]}
    tasks={}
    for m in MODES:
        common=[(x,idx["located",c,i,m])for (p,c,i,a),x in idx.items() if p=="free" and m==a]
        assert len(common)==35
        files=[z for z in common if z[0]["expected"]!="U" and all(v["choice"]!="no_file" for v in z)]
        tasks[m]=dict(fixed=paired_task(common,misses),both_files_visible=paired_task(files,misses))
    return dict(hashes={n:digest(n) for n in (BEFORE,*SEALS,"原计分.json","独立复算.json")},
                results=results,tasks=tasks,baseline_H=numbers())


def tests():
    def row(actual=False,missing=False,known=True):
        return defaultdict(bool,dict(expected="Y" if known else "U",orig="Y",
                     choice="no_file" if missing else ("Y" if actual else "N"),
                     recovered=actual,fields=actual,visible=actual,reported=not missing,
                     tier="both" if known else "full_only",error="none"))
    data=[(row(True),row(True)),(row(True),row(False,True))]+[(row(False,True),row())]*3
    out=metric(data)
    assert out["delta"]["V"]==1 and out["relaxed"]==[0,4]
    assert metric([(row(),row(False,True,False))])["relaxed"]==[0,0]
    for n in range(4):
        for picks in product(("Y","N","M"),repeat=2*n):
            seq=[row(v=="Y",v=="M")for v in picks]
            z=metric(list(zip(seq[::2],seq[1::2])))
            vals=[]
            for repl in product((0,1),repeat=picks.count("M")):
                it=iter(repl)
                vals.append(sum((1 if i%2==0 else -1)*(next(it) if v=="M" else int(v=="Y"))for i,v in enumerate(picks)))
            assert z["relaxed"]==[min(vals),max(vals)]
    print("OK",sum(3**(2*n) for n in range(4)),"bounded count patterns")


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2
    action=sys.argv[1]
    if action=="--test":
        tests()
    elif action=="--freeze":
        freeze()
    elif action=="--prior":
        assert read(BEFORE)["plan"]==prior()
        print("ok",EXPECT)
    elif action in ("--make","--check"):
        z=after()
        if action=="--make":
            write(OUTPUT,z)
        assert z==read(OUTPUT)
        for k,v in z["results"].items():
            t=v["all"]["fixed"]["total"]
            print(k,t["n"],t["delta"],t["relaxed"])
    else:
        raise SystemExit("use --test, --freeze, --prior, --make or --check")
