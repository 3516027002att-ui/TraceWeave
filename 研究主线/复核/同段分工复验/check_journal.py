"""Confirm publisher sentences separately from table cells read from the archived XML."""
import sys
from pathlib import Path
from lxml import html
from stage_scores import H,read,copy,lock,digest,sealed,validate_provider
from check_choices import save

NAME="刊本定位"
O=H/NAME


def collect(work):
    sealed(H/(NAME+"前.json"))
    r=read(O/"run.json")
    validate_provider(r)
    assert r["exit"]==0 and r["spec_sha256"]==digest(H/(NAME+".txt"))
    for f in ["rows.json","collect.py","d04.html","d12.html","t08.html"]:
        copy(work/f,O/f)
    lock(H/(NAME+"交回.json"),[H/(NAME+"前.json")]+list(O.iterdir()))


def check():
    sealed(H/(NAME+"前.json"))
    sealed(H/(NAME+"交回.json"))
    rows=read(O/"rows.json")
    assert [r["k"] for r in rows]==["d04","d12","t08"]
    spec=read(H/"资格.json")["records"]
    obs={}
    for r in rows:
        k=r["k"]
        p=O/(k+".html")
        assert r["bytes"]==p.stat().st_size and r["sha256"]==digest(p) and r["status"]==200
        assert r["url"]=="https://journals.plos.org/plosone/article?id="+spec[k]["doi"]
        x=html.fromstring(p.read_bytes().decode("utf8"))
        s=" ".join(x.text_content().split())
        terms={
          "d04":["column (2) of Table 6. The estimation findings reveal that after excluding extreme values, the GEA coefficients continue to pass the significance test at the 1% level",
                 "Table 7 presents the robustness test results","Table 6. Decomposition results of spatial effects.","Table 7. Robustness test."],
          "d12":["Table 12. Window width T = 13 Month Notebook computer GEKS chain price index.",
                 "1.003, 0.9732, 1.0091 and 1.0340","1.003 and 0.9995"],
          "t08":["Fig 4. The coded chromosome of each individual.","Fig 6. The coded chromosome of each individual.",
                 "the chromosome is composed of two parts","12 stations with a total length of 14.23 km"]
        }[k]
        if k=="d04":
            q,=[p for p in x.xpath("//p")if "column (2) of Table 6" in p.text_content()]
            links=[a.get("href")for a in q.xpath(".//a")if a.text_content().strip() in ("Table 6","Table 7")]
            assert links==["#pone-0332993-t006","#pone-0332993-t007"]
        for t in terms:assert t in s,t
        obs[k]=dict(uri=r["url"],terms=terms,positions=[s.index(t) for t in terms])
    save("刊本重查",obs)
    print("matched",sum(len(t["terms"]) for t in obs.values()),"publisher spans")


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="collect":collect(Path(sys.argv[2]))
    else:assert sys.argv[1:]==["--check"]
    check()
