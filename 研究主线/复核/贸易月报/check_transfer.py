"""A post-hoc ledger of 19 proposed uses. Tests local, inspectable properties, not prose quality."""
from prepare import HERE, read, verify, FREE
from check_proposals import verify_free
from collections import Counter
from pathlib import Path
from fractions import Fraction as Q
import argparse, json, re


def main():
    for n in ["自由封存.json","提议封存.json","两种分解封存.json","正文封存.json"]:
        verify(n)
    prior=read(HERE/"采用核对.json")
    decomposition=read(HERE/"两种分解核对.json")
    quotes=verify_free()
    out={}
    counts=Counter()
    for i,m in enumerate(FREE):
        doc=read(HERE/f"提议{i}/article.json")
        assert doc==read(HERE/f"正文/{m}.json")
        prop=read(HERE/f"提议{i}/result.json")
        raw=prior["months"][m]
        measured=decomposition["months"][m]
        assert measured["both_text"] and measured["both_table"]
        text=[r["text"] for r in doc]
        used={tuple(row[:2]):row[2:] for row in quotes[m]["uses"]}
        assert len(used)==len(quotes[m]["uses"])==len(raw["edges"])
        exhibits=[r["id"] for r in doc if "by Selected Countries and Areas" in r["text"]]
        country=[r for r in exhibits if "Census Basis" in text[r] or "Balance of Payments Basis" in text[r]]
        scope=lambda j:max(r for r in country if r<j)
        def has(n,j):
            return any(a==j for a,_ in prop[n-1]["quotes"])
        results=[]
        for w in raw["edges"]:
            a,b=w["source"],w["target"]
            j,s,[[l,h]]=used.pop((a,b))
            assert [j,l,h]==w["location"] and s==w["wording"]==text[j][l:h]
            assert text[j].count(s)==1
            z=dict(origin=a,receiver=b,anchor=[j,l,h,s],literal_coverage=w["coverage"])
            if w["reflected_subject"]:
                assert j==4 and has(a,1) and has(b,4) and not w["reverse"]
                subject,tail=text[4].split(" reflected ")
                assert subject in s and "goods and services deficit" in subject
                assert "goods deficit" in tail and "services surplus" in tail
                assert "$" not in subject
                z.update(kind="explained_event",topic=subject,components=tail,topic_quote_has_amount=False)
            elif w["coverage"]==["all","all"] and j in (1,3,7) and "$" in s and not "revised" in s:
                assert has(a,j) and has(b,j)
                vals=re.findall(r"\$([\d.]+) billion",s)
                assert vals
                z.update(kind="shared_measure",values=vals,
                         use="moving_window" if j==7 else ("monthly_level" if j==1 else "totals"))
            elif j==15 and "Census basis" in s:
                assert has(a,j) and has(b,j)
                [p]=[pid for pid in {doc[v]["parent"] for v,t in prop[b-1]["quotes"]} if pid is not None]
                assert j<p<22 and has(b,p) and not has(a,p)
                assert has(a,14) and has(a,22) and not has(b,14) and not has(b,22)
                z.update(kind="shared_scope",scope=j,parent=p)
            elif (("revised" in s) or (j==3 and s=="than March exports")):
                if j==1:
                    assert text[j].endswith("revised.") and has(b,1)
                    code="revised_baseline"
                elif "revised for" in s:
                    assert "In addition to these revisions" in text[j] and has(a,j)
                    titles=[v for v,_ in prop[b-1]["quotes"] if text[v].startswith("Revisions to ")]
                    assert len(titles)==1 and "December" in text[titles[0]]
                    code="multiple_revisions"
                else:
                    assert has(b,3) and "revised" not in text[3] and "annual revisions" in text[50]
                    code="needs_version"
                z.update(kind="revision",status=code)
            elif "Census Basis" in s or "quarter" in s or s=="Switzerland":
                vals=[v for v,_ in prop[b-1]["quotes"] if doc[v]["tag"]=="li" and v>min(country)]
                hi=sorted({scope(v) for v in vals})
                assert hi and all(has(a,r) for r in hi)
                if s=="Switzerland":
                    assert len(hi)==2 and all("Switzerland" in text[v] for v in vals)
                    assert all(not has(b,r) for r in hi)
                else:
                    assert len(hi)==1 and has(b,hi[0])
                z.update(kind="country_scope",headers=hi,receiver_cites_headers=[has(b,v) for v in hi])
            elif j==16 and s.startswith("Industrial supplies and materials"):
                assert not has(a,j) and has(b,j) and has(a,15)
                ids=[q["id"] for q in doc if q["parent"]==j]
                assert ids==[17,18,19] and all(has(b,v) for v in ids)
                def amount(t):
                    flag,num=re.search(r"(increased|decreased) \$([0-9.]+) billion",t).groups()
                    return Q(num)*(1 if flag=="increased" else -1)
                vals=[amount(text[v]) for v in [14,15,25,16,*ids]]
                assert vals[0]==vals[1]+vals[2]
                gap=sum(vals[4:])-vals[3]
                assert gap>4*Q(1,20)
                z.update(kind="missing_bridge",ids=ids,details=[str(t) for t in vals],extra=str(gap),
                         upper_rounding=str(4*Q(1,20)))
            else:
                raise ValueError((m,w))
            results.append(z)
            counts[z["kind"]]+=1
        assert not used
        out[m]=dict(edges=results,quoted_reflected=raw["connector_quoted"],decompositions=measured["residuals"])
    assert sum(counts.values())==19
    print(dict(counts))
    return {"checks":out,"counts":dict(counts)}


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument("--out",type=Path)
    g.add_argument("--check",type=Path)
    a=p.parse_args()
    result=main()
    if a.check:assert result==read(a.check)
    if a.out:
        with a.out.open("x",encoding="utf8") as f: json.dump(result,f,indent=1,ensure_ascii=False,allow_nan=False)
