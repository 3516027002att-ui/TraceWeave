"""Post-opening, one-paper audit. Standard library. Never accesses other experiments."""
from pathlib import Path
from zipfile import ZipFile
from fractions import Fraction as F
from xml.etree import ElementTree as ET
from math import sqrt
import hashlib
import json
import re
import sys

D = Path(__file__).resolve().parent
OUTPUT = D / "工时联查.json"
E = F(1, 2000)
ONE = (F(1), F(1))
ROW = [2, 24, 12, 8, 10, 14, 16, 18, 20, 22]
COMMON = [2, 4, 8, 10, 12, 14, 16, 18, 20, 22, 26]


def read(p):
    return json.loads((D / p).read_bytes())


def hashfile(p):
    return hashlib.sha256((D / p).read_bytes()).hexdigest()


def text(node):
    return " ".join("".join(node.itertext()).split())


def inputs():
    sources = {}
    for lock, path in [("取材封存.json", "取材/w18.xml"),
                       ("材料封存.json", "盲包/w18.json"),
                       ("材料封存.json", "answers.json"),
                       ("逐处阅读/w18-交回.json", "逐处阅读/w18/result.json")]:
        sources[path] = hashfile(path)
        assert sources[path] == read(lock)["files"][path]
    sources["w18.s001.docx"] = hashfile("w18.s001.docx")
    assert sources["w18.s001.docx"] == "842361fb37d7adfcc542aa89a97535e365c758554dd2ff9f5d483291ede65fdf"
    main = ET.parse(D / "取材/w18.xml").getroot()
    body = main.find("body")
    p = list(body.iter("p"))
    tables = [[[text(c) for c in r] for r in t.iter("tr")] for t in body.iter("table-wrap")]
    assert len(tables) == 4 and all(len(t) == 30 for t in tables)
    for t in tables:
        assert t[1][1:] == ["All", "All", "Women", "Men", "Women", "Men"]
        assert t[6][0] == "Female *Linguistics distance" and t[2][0] == "Linguistics distance"
        assert [r[0] for r in t] == [r[0] for r in tables[0]]
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with ZipFile(D / "w18.s001.docx") as z:
        doc = ET.fromstring(z.read("word/document.xml"))
    def wtext(node):
        return "".join(c.text or "" for c in node.iter(w+"t"))
    sup = [[[wtext(c) for c in r.findall(w+"tc")] for r in t.findall(w+"tr")] for t in doc.iter(w+"tbl")]
    assert len(sup) == 8 and len(sup[2]) == 31
    assert sup[2][1][1:] == ["LFP", "Employment"] and sup[2][16][1:] == ["Working hours", "ISEI"]
    assert all(sup[2][i][1:] == ["Women", "Men"]*4 for i in (2,17))
    assert sup[2][18][7] == " "
    assert sup[3][3][0] == "Linguistic proficiency" and sup[3][7][0] == "Female# linguistic proficiency"
    assert sup[3][0][-1] == "(10)" and sup[3][1][-1] == "ISEI"
    assert sup[6][3][0].strip() == "Linguistics distance" and sup[6][1][3] == "Women"
    letter, = (x for x in main.findall("sub-article") if x.get("id","").endswith(".r002"))
    review = [text(q) for q in letter.iter("p")]
    return sources, p, tables, sup, review


def val(s):
    return F(s.strip().strip("()*").replace(",", ""))


def iv(s):
    z = val(s)
    return z-E, z+E


def sub(x, y):
    return x[0]-y[1], x[1]-y[0]


def add(x, y):
    return x[0]+y[0], x[1]+y[1]


def mul(x, y):
    z = [a*b for a in x for b in y]
    return min(z), max(z)


def div(x, y):
    assert y[0]*y[1] > 0
    return mul(x, (1/y[1], 1/y[0]))


def mag(x):
    return (F(0) if x[0] <= 0 <= x[1] else min(map(abs,x))), max(map(abs,x))


def sq(x):
    a,b = mag(x)
    return a*a, b*b


def meet(*ranges):
    a,b = max(x[0] for x in ranges), min(x[1] for x in ranges)
    return (a,b) if a <= b else None


def view(x):
    return None if x is None else [float(a) for a in x]


def roots(x):
    return [sqrt(a) for a in x]


def projected(t):
    return {i: div(sub(iv(t[i][1]), iv(t[i][2])), iv(t[6][2])) for i in COMMON}


def nested(t):
    """Necessary constraints, plus a witness for displayed scalar equalities only."""
    n = int(val(t[28][2]))
    assert n == val(t[28][1])
    df = n-27
    g, se = iv(t[6][2]), iv(t[7][2])
    q = sq(div(g,se))
    def scale(u):
        return (df+1)/(df+u)
    lam = scale(q[1]), scale(q[0])
    r0,r1 = iv(t[29][1]),iv(t[29][2])
    mult = div(q, (F(df), F(df)))
    r0_needed = sub(r1,mul(sub(ONE,r1),mult))
    checks = {}
    proj = projected(t)
    for i in COMMON:
        old, new = iv(t[i+1][1]), iv(t[i+1][2])
        shift = sub(iv(t[i][1]),iv(t[i][2]))
        need = add(mul(lam,sq(old)),div(sq(shift),q))
        overlap = meet(need,sq(new))
        checks[t[i][0]] = dict(projection=view(proj[i]), predicted_se=roots(need),
                               observed_se=view(new), overlaps=bool(overlap))
    # For fixed q the R² and each pair of old/new estimates can be selected
    # independently in their respective printing intervals. Every interval below
    # is continuous. The minima and maxima decrease in q.
    def check_at(u):
        gap = (u/df,u/df)
        r0range = sub(r1,mul(sub(ONE,r1),gap))
        if not meet(r0range,r0):
            return False
        for i in COMMON:
            old,new = iv(t[i+1][1]),iv(t[i+1][2])
            shift2 = sq(sub(iv(t[i][1]),iv(t[i][2])))
            need = add(mul((scale(u),)*2,sq(old)),div(shift2,(u,u)))
            if not meet(need,sq(new)):
                return False
        return True
    center = (val(t[6][2])/val(t[7][2]))**2
    witness = next((u for u in [center,q[0],q[1],*((q[0]+(q[1]-q[0])*i/100) for i in range(1,100))]
                    if check_at(u)), None)
    sex_slope = add(iv(t[2][2]),g)
    # Ordinary homoskedastic OLS only. Evaluation by interval enclosure.
    cov = mul(mul((-1,-1),proj[2]),sq(se))
    se2 = add(add(sq(iv(t[3][2])),sq(se)),mul((2,2),cov))
    # Alternative using restricted column variance. Intersection sharpens bounds.
    se2alt = add(mul(lam,sq(iv(t[3][1]))),mul(sq(sub(ONE,proj[2])),sq(se)))
    se2 = meet(se2,se2alt)
    if se2 is not None and se2[0] > 0:
        labs = dict(SE=roots(se2),abs_t=roots(div(sq(sex_slope),se2)))
    else:
        labs = None
    simple = (mag(sub(iv(t[3][2]),se))[0],add(iv(t[3][2]),se)[1])
    center_cov = -(val(t[2][1])-val(t[2][2]))/val(t[6][2])*val(t[7][2])**2
    return dict(n=n,df=df,interaction_t2=view(q),variance_ratio=view(lam),
                restricted_R2=view(r0_needed),R2_overlap=view(meet(r0_needed,r0)),
                checks=checks, common_q_witness=str(witness) if witness is not None else None,
                women_slope=view(sex_slope), diag_only_SE=view(simple), cov=view(cov),
                center_SE=sqrt(val(t[3][2])**2 + val(t[7][2])**2 + 2*center_cov), nested=labs)


def beta(a,k,c,i):
    r = 3+15*(k//2)+ROW.index(i)
    j = c-2+4*(k%2)
    return a[r][j].strip()


def standards(ts,su):
    a = su[2]
    rows,stats,unavailable={}, {}, []
    for k,t in enumerate(ts):
        for c in range(3,7):
            j,off = c-2+4*(k%2), 15*(k//2)
            assert a[14+off][j] == t[28][c] and a[15+off][j] == t[29][c]
            n = int(val(t[28][c]))
            rank = 25+int(c>=5)  # intercept + 9/10 explicit slopes + 15 destination dummies
            df = n-rank
            assert sum(bool(t[i][c]) for i in range(2,27,2))+15 == rank
            rem = sub(ONE,iv(t[29][c]))
            for i in ROW:
                r = 3+15*(k//2)+ROW.index(i)
                assert a[r][0] == t[i][0]
                w = beta(a,k,c,i)
                key=f"T{k+1}.{c}.{i}"
                if not t[i][c]:
                    assert i == 24 and c<5 and not w
                    continue
                b,s = iv(t[i][c]),iv(t[i+1][c])
                lo2 = mag(b)[0]**2 * rem[0] / (s[1]**2 * df)
                # Lower bound with unknown effective design rank <= displayed full rank.
                weak2 = lo2 * df / (n-1)
                z = dict(raw=t[i][c], se=t[i+1][c], beta=w or None, df=df, min_abs=sqrt(lo2),
                         min_abs_weak=sqrt(weak2))
                if w:
                    z["passes"] = lo2 <= mag(iv(w))[1]**2
                    z["sign_ok"] = b[0]*iv(w)[1] >= 0 or b[1]*iv(w)[0]>=0 or mag(b)[0]==0 or mag(iv(w))[0]==0
                else:
                    unavailable.append(key)
                rows[key] = z
    assert unavailable==["T4.5.2"]
    assert su[0][0][1:]==["Men","Women"] and su[0][21][0]=="Linguistics distance"
    for k,t in enumerate(ts[:2]):
        for c,j in [(3,2),(4,1)]:
            n = int(val(t[28][c]))
            assert n == val(su[0][1][j])
            b = iv(t[2][c])
            std = iv(beta(a,k,c,2))
            sx = iv(su[0][22][j])
            need = div(mul(b,sx),std)
            bound2 = F(n,4*(n-1))
            rate = iv(su[0][2+k][j])
            # binary SD, endpoint extrema because both rates are strictly above 1/2
            assert rate[0]>F(1,2)
            by_rate = tuple(p*(1-p)*n/(n-1) for p in reversed(rate))
            stats[f"T{k+1}.{c}"]=dict(n=n,sx=view(sx),required_sd=view(need),binary_max=sqrt(bound2),
                   possible=need[0]**2<=bound2, rate=view(rate),rate_sd=roots(by_rate),
                   possible_with_rate=bool(meet(sq(need),by_rate)))
    across={}
    for c in range(3,7):
        ratios,omit={},{}
        for i in ROW:
            vals=[ts[k][i][c] for k in (0,1)]+[beta(a,k,c,i) for k in (0,1)]
            if not all(vals):
                omit[i]="absent"
                continue
            if any(mag(iv(v))[0]==0 for v in vals):
                omit[i]="rounding contains zero"
                continue
            b1,b2,y1,y2=map(iv,vals)
            ratios[i]=div(div(y1,b1),div(y2,b2)) # SD(employed)/SD(participating)
        joint=meet(*ratios.values())
        across[str(c)]=dict(ratios={str(i):view(v) for i,v in ratios.items()},excluded={str(i):s for i,s in omit.items()},
                            common=view(joint))
        if c<5:
            j=5-c
            p1,p2=iv(su[0][2][j]),iv(su[0][3][j])
            vv=lambda p:tuple(z*(1-z) for z in reversed(p))
            byrate=div(vv(p2),vv(p1))
            across[str(c)].update(rate=roots(byrate),compatible_if_rates=bool(joint and meet(sq(joint),byrate)))
    return dict(slopes=rows,excluded=unavailable,descriptive=stats,common_scale=across)


def roles(p,ts,su,review):
    ps = [text(z) for z in p]
    cites = [q.get("rid") for q in p[33].iter("xref")]
    assert [k[-4:] for k in cites] == ["t002","t001","t001"]
    pack = read("盲包/w18.json")["p"][2]
    assert "language distance exhibits a negative" in ps[33] and "language distance a negative" in pack
    assert all(q in pack for q in ("an analogous model to [REF]", "Consistent with the findings in [REF]"))
    got = [r for r in read("逐处阅读/w18/result.json") if r["p"]==2]
    truth = [r["j"] for r in read("answers.json")["w18"]["slots"] if r["p"]==2]
    assert [r["f"] for r in got] == truth == [3,1,1]
    assert all(r["quote"] in pack for r in got)
    assert "类比参照" in got[1]["use"] and "负效应" in got[2]["use"]
    assert "0.13" in ps[21] and "0.89" in ps[21] and "zero to one" in ps[21]
    assert "no gender disparities" in ps[50] and "occupational prestige" in ps[50]
    assert "linguistic proficiency" in review[14] and "reworded the hypotheses" in review[23]
    assert "lack of effect" in ps[53] and "working hours of migrant women" in ps[53]
    comparisons={}
    for i,t in enumerate(ts):
        male=iv(t[2][2])
        female=add(male,iv(t[6][2]))
        h=iv(t[4][2])
        cross=iv(t[6][2])
        comparisons[str(i+1)]=dict(men=view(male),women=view(female),change_in_gap=view(cross),
              gap_at_zero=view(h),gap_at_one=view(add(h,cross)),
              range_gap=view(add(h,mul(cross,(0,1)))))
    def half2(x):
        return x-F(1,200), x+F(1,200)
    span = sub(half2(F("0.89")), half2(F("0.13")))
    hours={}
    for label,b in [("pooled",iv(ts[2][2][1])),("men",iv(ts[2][2][2])),
                    ("women",add(iv(ts[2][2][2]),iv(ts[2][6][2])))]:
        hours[label]=dict(unit=view(b),zero_to_max=view(mul(b,half2(F("0.89")))),
                          observed_span=view(mul(b,span)))
    comp={}
    for k,t in enumerate(ts):
        lang,culture,literacy = (beta(su[2],k,5,i) for i in [2,24,12])
        verified = (mag(iv(lang))[0]>max(mag(iv(culture))[1],mag(iv(literacy))[1])) if lang else None
        comp[str(k+1)]=dict(lang=lang,culture=culture,literacy=literacy,greater=verified)
    return dict(cites=cites,cols=truth,quoted_roles=got[1:],comparisons=comparisons,hours=hours,
          A3_abs_complete_models_women=comp,A4_ISEI_proficiency=[su[3][i][-1] for i in [3,7,8]],
          A7_hours_women=[su[6][i][3] for i in [3,4,-2]],
          text={str(i):ps[i] for i in [13,15,16,17,18,21,24,31,32,33,38,39,44,50,53]},
          reply={str(i):review[i] for i in (14,23)})


def run():
    sources,p,tables,sup,review = inputs()
    a,b = map(projected,tables[:2])
    projections={tables[0][i][0]:view(meet(a[i],b[i])) for i in COMMON}
    bundle=dict(inputs=sources,roles=roles(p,tables,sup,review),shared_projection=projections,
                nested=[nested(t) for t in tables],standards=standards(tables,sup))
    return bundle


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in (["--make"],["--check"])
    report = run()
    if sys.argv[1]=="--make":
        with OUTPUT.open("x",encoding="utf-8") as out:
            json.dump(report,out,ensure_ascii=False,indent=1,allow_nan=False)
    assert report == read(OUTPUT)
    print("projections incompatible", [k for k,v in report["shared_projection"].items() if v is None])
    for i,r in enumerate(report["nested"]):
        print(i+1,r["df"],r["common_q_witness"],r["nested"],
              [k for k,v in r["checks"].items() if not v["overlaps"]])
    std=report["standards"]
    print('slopes',len(std["slopes"]),[k for k,v in std["slopes"].items() if not v.get("passes") or not v.get("sign_ok")])
    for k,r in std["descriptive"].items():
        print(k,r["required_sd"],r["possible"],r["possible_with_rate"])
    for k,r in std["common_scale"].items():
        print(k,r["common"],r.get("rate"),r.get("compatible_if_rates"))
