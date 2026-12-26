"""Reconstruct raw worlds and compare overlapping observations using lost-answer witnesses."""
from pathlib import Path
import sys, json, re
from collections import Counter, defaultdict
from itertools import combinations, product

ROOT=Path(__file__).resolve().parent
GOODS=ROOT.parent/"同组子项"
TR=ROOT.parent/"贸易月报"
sys.path.insert(0,str(GOODS))
from verify_passes import cli, verify, read
from check_class import table, stylebook
from make import generate

SLOTS=(1,2,4)
BLOCKS=(3,5)
def keys(v):
    return [b for b in (1,2,4,8) if v&b]


def lex(x):
    name=re.sub(r"\([0-9]+\)\s*$","",x).lower()
    return tuple(sorted(re.findall("[a-z0-9]+",name)))


def world_tables():
    books={}
    for path in sorted((TR/"检验附件").glob("*.xlsx")):
        styles=stylebook(path)
        for h in (7,8):
            _,d,style=table(path,h)
            assert d["D6"].strip()=="Monthly" and d["D7"].strip()=="Change"
            assert ("Exports" if h==7 else "Imports") in d["A3"]
            ids=defaultdict(list)
            for col,s in d.items():
                if not col.startswith("A") or not col[1:].isdecimal():continue
                i=int(col[1:])
                if i<=10 or not s or d.get("B"+str(i)) is None or styles[style[col]][0]:continue
                ids[lex(s)].append((i,d.get("D"+str(i))))
            books[path.stem,h]={a:v[0] for a,v in ids.items() if len(v)==1 and type(v[0][1])==int}
    assert len(books)==24
    return books


def records():
    info=generate()[0]
    g=read(GOODS/"groups.json")
    assert g==info
    books=world_tables()
    singles=Counter()
    for m in sorted(set(q[0] for q in books)):
        doc=read(TR/f"正文/{m}.json")
        byhead=defaultdict(list)
        limit=min([r["id"] for r in doc if r["text"].startswith("Annual Summary for")]+[len(doc)])
        # Recover memberships from the original nested list and the nearest general direction heading.
        heading=None
        for r in doc[:limit]:
            t=r["text"]
            if re.match(r"(Exports|Imports)\s*\(exhibits?\b",t,re.I):
                heading=r["id"]
            if r["parent"] is None:continue
            assert heading is not None
            child_id=r["id"]
            text=t.split(" increased $")[0].split(" decreased $")[0]
            assert text!=t
            byhead[heading].append((child_id,text,r["parent"]))
            singles[m]+=1
        expected=[c["id"] for a in g["months"][m]["groups"] if a["parent"]["id"]<limit for c in a["children"]]
        assert sorted(expected)==sorted(t[0] for v in byhead.values() for t in v)
        for head,items in sorted(byhead.items()):
            h=7 if doc[head]["text"].lower().startswith("exports") else 8
            for (i,x,p),(j,y,q) in combinations(items,2):
                worlds=[]
                for (date,side),look in books.items():
                    a=look.get(lex(x))
                    b=look.get(lex(y))
                    if a and b and a[0]!=b[0]:
                        worlds.append([date,side,a[0],b[0],a[1],b[1]])
                yield [m,head,h,i,j],worlds,[x,y],p==q
    assert sum(singles.values())==143


def basis(worlds, actual):
    def obs(z):
        h,a,b=z[1],z[4],z[5]
        sign=lambda n:(n>0)-(n<0)
        return (h,a,b),(h,sign(a),sign(b),sign(a-b))
    def diff(x,y):
        return sum(1<<i for i,(a,b) in enumerate(zip(x,y)) if a!=b)
    u,v=obs(actual)
    return [(diff(u,a),diff(v,b)) for a,b in map(obs,worlds)]


def aggregate(obs):
    return sum(1<<i for i,x in enumerate(BLOCKS) if obs&x)


def union(indices):
    return (3 if indices&1 else 0)|(5 if indices&2 else 0)


def calc(rows,T):
    lost=[0]*8
    for s in range(8):
        for d,r in rows:
            if not d&s:lost[s]|=r&T
    def clean(fields):
        out=[]
        for s in range(1<<len(fields)):
            expand=(lambda t:t) if fields==SLOTS else union
            if lost[expand(s)]:continue
            value=[lost[expand(s^(1<<i))] if s&(1<<i) else 0 for i in range(len(fields))]
            if all(value[i] for i in range(len(fields)) if s&(1<<i)):out.append([s,*value])
        return out
    small,groups=clean(SLOTS),clean(BLOCKS)
    def merge(fam):
        total=[0,0]
        for s,x,y in fam:
            total[0]|=x
            total[1]|=y
        return total
    direct=merge(groups)
    proj={t:[0,0] for t in ("touch","covers","erase")}
    same=[0,0]
    for s,*_ in small:
        covers=[c for c in range(4) if not s&~union(c) and all(s&~union(c^i) for i in keys(c))]
        for method,candidates in [("touch",[aggregate(s)]),("covers",covers),("erase",covers)]:
            for c in candidates:
                for i,b in enumerate(BLOCKS):
                    if not c&(1<<i):continue
                    avail=union(c^(1<<i))
                    proj[method][i]|=lost[avail if method!="erase" else (avail&~b)]
                    if method=="covers":
                        for d,r in rows:
                            if not d&avail and (s&d).bit_count()==1:
                                same[i]|=r&T
    assert proj["covers"]==direct
    # Maximize compatible partners before looking for a witness. No minimal-family enumeration here.
    by_boundary=[0,0]
    compatible=[0,0]
    for i,b in enumerate(BLOCKS):
        for d,r in rows:
            if not (d&b and r&T):continue
            others=union(3^aggregate(d))
            if lost[b|others]:continue
            by_boundary[i]|=r&T
            if any(not lost[((b|others)&~d)|j] for j in keys(d&b)):
                compatible[i]|=r&T
        assert not (proj["touch"][i]&~direct[i]) and not (direct[i]&~proj["erase"][i])
    assert direct==by_boundary and same==compatible
    return [small,groups],direct,proj,same


def main():
    verify(ROOT/"执行前.json")
    verify(ROOT/"执行封存.json")
    received=read(ROOT/"执行/shared.json")
    stats=Counter()
    groups=defaultdict(Counter)
    example={}
    results=[]
    for (where,worlds,names,co),given in zip(records(),received,strict=True):
        m,head,h,left,right=where
        assert given[:6]==where+[worlds],(where,given[:5])
        tag="same" if co else "different"
        stats["pairs"]+=1
        stats["worlds"]+=len(worlds)
        groups[tag]["pairs"]+=1
        found=[q for q in worlds if q[:2]==[m,h]]
        if not found:
            assert given[6] is None
            stats["missing"]+=1
            continue
        [actual]=found
        facts=basis(worlds,actual)
        assert len(given[6])==16
        counts=Counter()
        for t,out in enumerate(given[6]):
            expected,roles,methods,same=calc(facts,t)
            assert expected==out,(where,t)
            counts["targets"]+=1
            for i in range(2):
                for q in keys(t):
                    counts["checks"]+=1
                    counts["direct"]+=int(bool(roles[i]&q))
                    flags=dict(missed=bool((roles[i]&~methods["touch"][i])&q),
                               false_positive=bool((methods["erase"][i]&~roles[i])&q),
                               joint_only=bool((roles[i]&~same[i])&q))
                    for label,active in flags.items():
                        if active:
                            counts[label]+=1
                            counts[label+"_"+str(q)]+=1
                            rec=dict(source=where,names=names,original=actual,goals=t,index=i,question=q,
                                     families=out,readout=methods,roles=roles,one=same)
                            example.setdefault(label,rec)
                            example.setdefault(label+"_"+str(q),rec)
        if m=="2024-07" and (left,right)==(17,21):
            example["july"]=dict(where=where,actual=actual,names=names,samples=given[6])
        for label in ["missed","false_positive","joint_only"]:
            counts["any_"+label]=int(counts[label]>0)
        groups[tag].update(counts)
        stats.update(counts)
        results.append([where,names,len(worlds),dict(counts)])
    print(dict(stats))
    return dict(total=dict(stats),by_parent=dict(groups),examples=example,individual=results)


if __name__=="__main__":
    cli(main)
