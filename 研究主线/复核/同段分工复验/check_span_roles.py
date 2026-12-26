"""Check locations and role evidence in published XML. No model or submission access."""
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET
from hashlib import sha256
import argparse, json, re

BASE=Path(__file__).resolve().parent
OLD=BASE.with_name("一段里的不同用处")
OUTPUT=BASE/"原文范围与用途.json"


def text(node):
    return " ".join("".join(node.itertext()).split())


def tables(node):
    return [[text(v) for v in row] for row in node.findall(".//tr")]


def main():
    inputs={}
    def read(path):
        raw=path.read_bytes()
        inputs[path.relative_to(BASE.parent).as_posix()]=sha256(raw).hexdigest()
        return raw
    def js(path):
        return json.loads(read(path))
    report=js(BASE/"分组与配对复核.json")
    docs={}
    for key,home in [(True,OLD),(False,BASE)]:
        docs[key]=[js(home/(z+".json")) for z in ["地址","原件逐处","answers"]]
    rows=js(BASE/"同源复算程序1/output/rows.json")
    lookup={(r["doc"],r["method"]):r["picks"] for r in rows}
    expected={"h0":17,"s15":62,"s16":53,"u04":44,"t08":88,"t10":55,"t18":40}
    maps={}
    for doc,p in [("h0",4),("s16",6)]+[(row[0],row[1]) for row in report["all_six_reverse"]]:
        old=doc=="h0"
        addr,orig,data=docs[old]
        xml=BASE.parent/"隐去图表编号/原件/h0.xml" if old else BASE/"取材"/(doc+".xml")
        tree=ET.fromstring(read(xml))
        ps=tree.findall(".//body//p")
        packet=orig[doc]["paragraphs"][p]
        match=[i for i,x in enumerate(ps) if text(x)==" ".join(packet["text"].split())]
        assert match==[expected[doc]],(doc,match)
        par=ps[match[0]]
        xrefs=[(text(x),x.get("rid")) for x in par.findall(".//xref")]
        ids=addr[doc]["ids"]
        target=[(label,i) for label,i in xrefs if i in ids]
        assert [i for _,i in target]==packet["targets"]
        slots=data[doc]["slots"]
        indices=[i for i,s in enumerate(slots) if s["p"]==p]
        cols=[slots[i]["j"] for i in indices]
        assert [ids[j] for j in cols]==packet["targets"]
        m=maps[doc]=dict(doi=tree.findtext('.//article-id[@pub-id-type="doi"]'),p=p,
                         orig=packet["orig"],body_p=match[0],direct=target,other=[z for z in xrefs if z not in target],
                         sites=indices,cols=cols,at=[slots[i]["at"] for i in indices],
                         risk=[slots[i]["risk"] for i in indices],
                         picks={k:[lookup[doc,k][i] for i in indices] for k in ("T","Tqwen12")})
        def item(suffix):
            found=[v for v in tree.iter() if v.get("id","").endswith("."+suffix)]
            assert len(found)==1,suffix
            return found[0]
        if doc=="h0":
            assert cols==[5,22,16] and all(m["risk"]) and "Figs 12–14" in text(par)
            figures=[item(f"g{i:03}") for i in range(12,15)]
            names=[text(fig.find("label")) for fig in figures]
            assert names==["Fig 12","Fig 13","Fig 14"]
            assert all(text(x.find("caption")).startswith(str(y)+" ") for x,y in zip(figures,range(2024,2027)))
            assert all("log–log" in text(x.find("caption")) for x in figures)
            m["expanded_cols"]=[ids.index(x.get("id")) for x in figures]
            assert m["expanded_cols"]==[5,20,22]
            m["xml_order"]=[text(x.find("label")) for x in tree.iter("fig") if x in figures]
            assert m["xml_order"]==["Fig 12","Fig 14","Fig 13"]
            t=tables(item("t002"))
            assert t[0][-1]=="KS statistics" and [v[0] for v in t[1:]]==["2024","2025","2026"]
            m["KS"]={v[0]:v[-1] for v in t[1:]}
            assert m["KS"]["2025"]=="0.01608"
        if doc=="s15":
            assert [v[0] for v in target]==["Table 4B","Table 5B","4C","5C","4D","5D"]
            assert m["other"][0][0]=="S4 Table" and len(m["other"])==1
            m["age15_17"]={}
            for suffix in ("t004","t005"):
                t=tables(item(suffix))
                mode=None
                parts={}
                for row in t:
                    if re.match(r"^[a-d]\)",row[0]):
                        mode=row[0][0]
                        parts[mode]={"scope":row[0]}
                    if row[0].startswith("15–17 Years"):
                        assert mode and "row" not in parts[mode]
                        parts[mode]["row"]=row
                for name,scope in zip("bcd",["out of school","in school","not completed lower secondary"]):
                    assert scope in parts[name]["scope"] and "row" in parts[name]
                m["age15_17"][suffix]=dict(header=t[0],sections=parts)
                b=parts["b"]["row"]
                if suffix=="t004":
                    assert "non-beneficiaries" in t[0][3] and "Fully Adjusted" in t[0][8]
                    assert b[3:6]==["25.0","44.7","19.7"] and b[8]=="4.6 (1.1−18.9)"
                else:
                    assert "if none" in t[0][2] and "if all" in t[0][3]
                    assert b[2:5]==["24.2 (8.0−45.9)","44.7 (30.7−60.4)","20.5 (-2.8 to 42.6)"]
        if doc=="s16":
            assert cols==[3,4] and m["picks"]["Tqwen12"]==[4,3] and m["at"]==[32,35]
            assert "mid adolescence (Table 4) and late adolescence (Table 5)" in text(par)
            m["captions"]=[text(item(x).find("caption")) for x in ("t004","t005")]
            assert all(s+" adolescence" in t for s,t in zip(("mid","late"),m["captions"]))
        if doc=="t08":
            assert cols==[4,19] and all(x==[19,19] for x in m["picks"].values())
            first,second=item("t003"),item("t010")
            linear=list(tree.find(".//body").iter())
            order=[linear.index(n) for n in (first,par,second,ps[89])]
            assert order==sorted(order)
            m["xml_preorder"]=order
            spec={s:(label,v) for s,label,v in tables(first)}
            r=tables(second)
            assert r[0]==["Experiments","R","p m","ε","Passenger cost (s)","Computing time (s)"]
            assert [spec[k][1] for k in r[0][1:4]]==r[1][1:4]==["20","0.8","0.01%"]
            assert "termination" in spec["ε"][0] and "Experiments 1–3, 4–7 and 8–11" in text(ps[89])
            assert "prefer to using ε = 0.01%" in text(ps[89])
            m["same_inputs"]=r[1][1:4]
            body={row[0]:row[1:] for row in r[1:]}
            delta=[]
            for a,b in [("1","Basic scenario"),("4","5"),("8","9")]:
                left,right=body[a],body[b]
                assert left[:2]==right[:2] and (left[2],right[2])==("0.005%","0.01%")
                d=[Decimal(y)-Decimal(x) for x,y in zip(left[3:],right[3:])]
                assert d[0]>0>d[1]
                delta.append(dict(rows=[a,b],prob=left[1],dcost=str(d[0]),dtime=str(d[1])))
            m["time_tradeoff"]=delta
    assert set(expected)==set(maps)
    return dict(input_hashes=inputs,locations=maps)


if __name__=="__main__":
    assert __debug__
    cli=argparse.ArgumentParser()
    cli.add_argument("--make",action="store_true")
    opt=cli.parse_args()
    out=json.dumps(main(),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    if opt.make:
        with OUTPUT.open("x",encoding="utf8") as f:
            f.write(out)
    assert out==OUTPUT.read_text(encoding="utf8")
    data=json.loads(out)["locations"]
    print("OK",[(k,r["body_p"]) for k,r in data.items()],data["t08"]["time_tradeoff"])
