"""Post-hoc primary-source checks. Verifies references, arithmetic, and specific textual contrasts only."""
from decimal import Decimal as D
from itertools import permutations, combinations, accumulate
from math import prod, fsum
import re,sys
from lxml import etree as ET
from stage_scores import H,read,digest,sealed
from check_choices import np,save
from results import CORE

def plain(el):
    return " ".join("".join(el.itertext()).split())


def table(x,n):
    t,=x.xpath('//table-wrap[label="Table %d"]'%n)
    return [[plain(c)for c in row.xpath("./td|./th")]for row in t.xpath(".//tr")]


def quarter_checks(x):
    tab=table(x,12)
    pairs={tuple(map(int,r[i].split(","))):r[i+1] for r in tab[1:]for i in (0,2,4)}
    assert len(pairs)==12
    links=[pairs[(j,j+1)]for j in range(1,13)]
    assert links==["1.01","0.99","1.03","0.99","0.96","0.99","0.97","0.99","1.07","0.97","1.13","0.90"]
    para=[plain(p)for p in x.xpath("//body//p")]
    assert any("from August 2023 to December 2024" in t and "notebook" in t for t in para)
    assert any("first 13 months of the 17 months" in t for t in para)
    i,=[j for j,t in enumerate(para) if "most of the monthly price index of GEKS" in t]
    assert para[i].count("Table 12")==2 and "geometric average" in para[i]
    targets=re.findall(r"\b\d\.\d{3,4}\b",para[i])
    assert targets==["1.003","0.9732","1.0091","1.0340"],targets
    after,=[q for q in para if "1.003 and 0.9995" in q]
    assert "fourth quarter of 2024" in after and "0.9993 and 0.9990" in after
    tail,=[q for q in para if "month-on-month RYGEKS" in q and "1.0160" in q]
    extra=re.findall(r"\d\.\d{4}",tail)
    assert extra==["1.0160","0.9837","0.9751","0.9912"]
    targets+=["0.9995"]
    series=links+extra
    # Rounding intervals are intentionally closed. Compare cubes as exact decimals.
    def interval(s):
        f=D(s);rad=D(5)*D(10)**(f.as_tuple().exponent-1)
        return f-rad,f+rad
    groups=[]
    for j in range(14):
        src=series[j:j+3]
        lo,hi=[prod(interval(z)[t]for z in src)for t in (0,1)]
        matches=[s for s in targets if lo<=interval(s)[1]**3 and interval(s)[0]**3<=hi]
        groups.append(dict(first_link=[j+1,j+2],values=src,geomean=float(prod(map(D,src)))**(1/3),
                           cube_bounds=[str(lo),str(hi)],approx_bounds=[float(t)**(1/3) for t in [lo,hi]],compatible=matches))
    assert not any("1.0340" in s["compatible"]for s in groups)
    in_calendar=[]
    for n,s in enumerate(targets):
        j=1+3*n
        in_calendar.append(dict(reported=s,calculation=groups[j]))
    assert [q['reported']in q['calculation']['compatible']for q in in_calendar]==[True,True,True,False,False]
    # A constructed assay on printed entries; no claim that the changed table is a valid raw survey.
    def values(txt):
        series=list(map(D,txt))
        return [sum(D(".9")<=z<=D("1.1")for z in series),sum(D(".9")<z<D("1.1")for z in series),
                str(prod(series[1:4])), float(prod(series[1:4]))**(1/3)]
    swapped=links[:];swapped[1],swapped[4]=swapped[4],swapped[1]
    assert sorted(swapped)==sorted(links) and values(swapped)[:2]==values(links)[:2]
    assert values(links)[3]>1>values(swapped)[3]
    # A different constructed assay leaves all 4 quarterly products fixed by altering only Sep 2023.
    out=links[:];out[0]="1.11"
    assert values(out)[2]==values(links)[2] and values(out)[0]!=values(links)[0]
    return dict(months=series,all_windows=groups,calendar=in_calendar,original=values(links),swap=values(swapped),
                outside=values(out),same_previous_quarter=["1.003","1.003"],dates="2023-08 to 2024-12")


def kunming(x):
    rows=table(x,1);weights=[D(r[-1])for r in rows[1:]]
    assert len(weights)==16 and sum(weights)==1 and rows[0][-1]=="Weights"
    for i,r in enumerate(rows[1:],1):assert f"(X{i})" in "".join(r)
    raw=table(x,3)
    matrix=[r[j:j+6] for j in [0,6] for r in raw[1:]]
    assert [r[0]for r in matrix]==["μ"+str(i) for i in range(1,17)]
    A=[list(map(D,r[1:])) for r in matrix]
    assert all(sum(r)==1 for r in A)
    out=table(x,4)[-1]
    assert out[0]=="2020" and out[-1]=="near overload"
    y=[sum(u*v for u,v in zip(weights,c,strict=True))for c in zip(*A,strict=True)]
    h=list(accumulate(y))
    assert sum(y)==1 and h[1]<D(".5")<h[2]
    body=plain(x.find('body'))
    assert "0.2666" in body and "0.5835" in body and out[7]=="0.2667"
    assert "h2=f1+f2" in body.replace(" ","") and "third grade" in body
    d=read(H/"原件逐处.json")["u18"]["paragraphs"][3]
    truth=[int(t[-3:]) for t in d["targets"]]
    assert truth==[1,3,4,5]
    cols=[6,5,1,9]
    tests={}
    with np.load(H/"全体提议/combined.npz")as z:
        for method in CORE:
            X=z["u18_"+method][3:7]
            def sc(order):return fsum(X[i,cols[j]]for i,j in enumerate(order))
            s0=sc(range(4))
            opts=sorted(((sc(t),list(t)) for t in permutations(range(4))),reverse=True)
            assert len(opts)==24 and opts[1][0]==s0 and opts[0][1]==[1,2,0,3]
            diff={}
            for i,j in combinations(range(4),2):
                t=list(range(4));t[i],t[j]=t[j],t[i]
                diff[str(i)+str(j)]=s0-sc(t)
            assert min(diff.values())>1e-8
            tests[method]=dict(original=s0,top=opts[0][0],order=[truth[i] for i in opts[0][1]],
                               first_two_true_scores=X[:2,cols[:2]].tolist(),
                               top_columns=X.argmax(1).tolist(),swap_margin=diff)
    return dict(weights=list(map(str,weights)),components=list(map(str,y)),sums=list(map(str,h)),table4=out,proposals=tests)


def run():
    for name in ["提议齐备","指派核算封存","核验前总封存","全文同源复算交回"]:
        sealed(H/(name+".json"))
    refs=read(H/"原件范围.json")
    direct=read(H/"原件逐处.json")
    out={}
    for k,g,targets in (("u02",0,["g001","g001"]),("u07",1,["g002","g002"]),("d12",12,["t012","t012"]),
                        ("d04",6,["t006","t007"]),("u18",3,["t001","t003","t004","t005"]),
                        ("t08",6,["g004"]),("t08",8,["g006"])):
        p=H/refs[k]["path"]
        assert digest(p)==refs[k]["sha"]
        x=ET.parse(str(p))
        s=direct[k]["paragraphs"][g]
        assert s["p"]==g and [t.split(".")[-1]for t in s["targets"]]==targets
        paras=x.xpath('//body//p[xref[@rid="%s"]]'%s["targets"][0])
        def norm(a):return re.sub(r"\s+","",a)
        orig,=[n for n in paras if norm(plain(n)).startswith(norm(s["text"])[:75])]
        got=[t.get('rid') for t in orig.xpath('./xref[@ref-type="table" or @ref-type="fig"]')]
        assert got==s["targets"],(k,g,got)
        t=plain(orig)
        row=out[k+"_"+str(g)]=dict(source=refs[k]["path"],hash=refs[k]["sha"],body_index=s["orig"],
            paragraph=s["text"],direct_targets=got,doi=read(H/"资格.json")["records"][k]["doi"])
        if k=="u02":
            assert "illustrated in Fig 1" in t and t.endswith("The conceptual model is shown as Fig 1.")
            assert "eight core dimensions" in t and "critical moderating role" in t
        if k=="u07":
            assert "Figs 2 (a) and (b)" in t and "Fig 2(c)" in t and "27 cities" in t
            t1=plain(x.xpath('//fig[@id="pone.0319638.g002"]/caption')[0])
            assert "(c) 27 major cities" in t1
            row["caption"]=t1
        if k=="d12":row["quarters"]=quarter_checks(x)
        if k=="d04":
            a,b=table(x,6),table(x,7)
            assert "column (2) of Table 6" in t and "1% level" in t and "Table 7 presents" in t
            for tab,label,coef in [(a,"Indirect effect","0.0027**("),(b,"Test after truncation","0.0077***(")]:
                assert tab[0][2]==label and tab[1][1]=="(2)" and tab[2][0]=="GEA" and tab[2][2].startswith(coef)
            notes=[" ".join(plain(n)for n in x.xpath('//table-wrap[label="Table %d"]/table-wrap-foot'%i))for i in (6,7)]
            assert all("10%, 5%, and 1%" in s for s in notes)
            row.update(table6=a[:3],table7=b[:3],notes=notes)
        if k=="u18":row["kunming"]=kunming(x)
        if k=="t08":
            a,b=[x.xpath('//fig[@id="pone.0296018.g00%d"]'%i)[0] for i in (4,6)]
            assert plain(a.find("caption"))==plain(b.find("caption"))=="The coded chromosome of each individual."
            row["caption"]=plain(a.find("caption"))
            row["image"]=x.xpath('//fig[@id="%s"]//graphic[@content-type="image"]'%got[0])[0].get("{http://www.w3.org/1999/xlink}href")
    print("source paragraphs",list(out))
    save("原段重查",out)


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--after-seal"]
    run()
