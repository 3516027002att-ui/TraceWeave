"""After inspection: refine column stops and parse signed downstream references.
Keep trace.py & trace.json byte-exact. Only test the reported two instances, no new search claim.
"""
from pathlib import Path
import importlib.util, json, re, sys
from decimal import Decimal
from itertools import product
D=Path(__file__).resolve().parent
src=importlib.util.spec_from_file_location("local_trace",D/"trace.py")
t=importlib.util.module_from_spec(src)
src.loader.exec_module(t)
edge=re.compile(r"\bcolumns?\s+\(\d+\)(?:\s+and\s+\(\d+\))?(?:\s+of\s+Table\s+\d+)?",re.I)
pred=re.compile(r"\b(?:the )?estimate of ([α-ω]\d+)\b",re.I)
amount=re.compile(r"(?<![\d.])(\d+\.\d+) (puzzles lower|more puzzle)\b")
def window(text,site):
    a,b,name=site
    first=edge.match(text,a)
    assert first and first.end()==b and text[a:b]==name
    after=edge.search(text,b)
    return after.start() if after else len(text)
def values(text,site,total):
    end=window(text,site)
    return end,[z for z in t.mentions(text,r"(?<![\d.])"+re.escape(total)+r"(?!\d)")if site[1]<=z[0] and z[1]<=end]
def downstream(text):
    # The sign is in 'lower' / 'more', not in a table cell or the expected answer.
    result={}
    for m in pred.finditer(text):
        # Sentence boundary only at a period followed by whitespace/end.
        rest=text[m.end():]
        stop=re.search(r"\.(?:\s|$)",rest)
        end=m.end()+stop.start() if stop else len(text)
        matches=list(amount.finditer(text,m.end(),end))
        if len(matches)!=1 or pred.search(text,m.end(),end):raise ValueError("ambiguous downstream phrase")
        q,=matches
        if m[1]in result:raise ValueError("repeated label")
        result[m[1]]=[str(Decimal(q[1])*(-1 if q[2].endswith("lower") else 1)),
                      t.coord(text,m),t.coord(text,q)]
    return result
def make():
    assert t.sha(D/"trace.py")=="88b5946a98c9104fed8b6c82a30422e7a6439893565a8d6b41634e80ceb30f01"
    assert t.sha(D/"trace.json")=="d3cac125f97ea582cef195fddcbff5c2a62db55bb259c2d1adb66b08f41a67a3"
    files=t.load(D.parent/"原件范围.json")
    assert t.sha(D.parent/"原件范围.json")=="39088dc6d8ae02a79ecb49c44314d51a206f3a2685c73356d34d2f837cc5cb29"
    old=t.load(D/"trace.json")
    assert t.scan(files)=={k:old[k] for k in ("totals","items")}
    pp=t.read_xml("w01",files).findall(".//p")
    text=t.txt(pp[50])
    later=downstream(text)
    assert len(later)==2
    scopes=[]
    choices=[]
    for record in old["items"]:
        link,=record["links"]
        report=t.txt(pp[record["report"]])
        site=link["scope"]
        stop,where=values(report,site,link["total"])
        assert stop<=link["end"] and where==link["total_span"]
        assert edge.match(report,stop)[0].lower().startswith("columns (2) and (3)")
        # Make a false copy outside the scope, then remove the correctly scoped copy.
        extra=report+" "+link["total"]+"."
        assert values(extra,site,link["total"])==(stop,where)
        removed=extra[:where[0][0]]+" "*len(link["total"])+extra[where[0][1]:]
        assert values(removed,site,link["total"])==(stop,[])
        scopes.append(dict(p=record["report"],site=site,old=link["end"],stop=stop,found=where))
        a,b=link["values"]
        assert a[0]not in later and b[0]in later
        assert link["table"]in pp[50].xpath('.//xref[@ref-type="table"]/@rid')
        choices.append(([Decimal(b[-1]),Decimal(a[-1])],Decimal(later[b[0]][0])))
    # Observations only. Swapped role assignments are errors, not alternative readings of full XML.
    worlds={}
    for seq in product((0,1),repeat=len(choices)):
        obs=[(v[j],truth) for j,(v,truth) in zip(seq,choices,strict=True)]
        worlds["".join(map(str,seq))]=dict(sign=[a*b>0 for a,b in obs],exact=[a==b for a,b in obs])
    survivors={key:[z for z,row in worlds.items()if all(row[key])]for key in ("sign","exact")}
    assert survivors==dict(sign=["00","01"],exact=["00"])
    assert [q["p"]for q in scopes if q["old"]!=q["stop"]]==[38]
    return dict(scopes=scopes,downstream=later,worlds=worlds,survivors=survivors)
if __name__=="__main__":
    assert __debug__
    mode,=sys.argv[1:]
    assert mode in ("save","check")
    res=make()
    out=D/"scope.json"
    if mode=="save":
        with out.open("x",encoding="utf8",newline="\n")as f:json.dump(res,f,ensure_ascii=False,indent=1)
    assert res==t.load(out)
    print(t.sha(out),res)
