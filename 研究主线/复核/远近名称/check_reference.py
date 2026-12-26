"""Class choices by common thresholds. Check the affine identity against each supplied distance."""
from check_tree import ROOT, BATCH, OLD, V, np, read, verify, Counter, cli, MODELS
from collections import defaultdict
from itertools import product, combinations

MODES = ["raw","match","isolate","fixed","next","all"]
EPS=1e-8


def features(k, raw, labels):
    slots=defaultdict(list)
    for m,j,r,p,d in raw["records"]:
        if (p=="" or p=="Category" or p in labels) and (m>="2025" or r in "IB"):
            slots[d["batch"]].append(((m,j,r,labels.index(p) if p in labels else 4),d["row"]))
    out=defaultdict(dict)
    for batch,need in slots.items():
        info=read(BATCH/k/(batch+".json"))
        with np.load(BATCH/k/(batch+".npz")) as data:
            for h in data.files:
                values=data[h].astype(float)
                for key,n in need:
                    _,_,s,t=info["refs"][n]
                    assert key not in out[h]
                    out[h][key]=values[s:t].mean(axis=0)
    return out


def choice(d):
    p=np.flatnonzero(np.array(d)<=min(d)+EPS)
    return int(p[0]) if len(p)==1 else None


def grade(xs,submitted,base,level):
    train=sorted({(m,j) for m,j,r,p in xs if m<"2025"})
    test=sorted({(m,j) for m,j,r,p in xs if m>="2025"})
    assert len(train)==44 and len(test)==38
    next_at={a:b for seq in (train,test) for a,b in zip(seq,seq[1:]+seq[:1])}
    origins={(r["month"],r["id"]):r for r in base["rows"]}
    assert list(origins)==test and set(submitted)==set(MODES)
    def refs(m,j,v):
        x=xs[m,j,v,0]
        return dict(raw=np.zeros_like(x),match=xs[m,j,v,4],isolate=xs[m,j,"I",4],
                  fixed=xs[m,j,"B",4], next=xs[(*next_at[m,j],v,4)],
                  all=np.stack([xs[m,j,v,p] for p in range(4)]).mean(axis=0))
    mat=np.stack([np.mean([xs[m,j,"B",p] for m,j in train],axis=0) for p in range(4)])
    common=mat-mat[0]
    # No reference can rotate these three directions. It only shifts the reference point.
    def center(mode):
        return np.mean([refs(m,j,"B")[mode] for m,j in train],axis=0)
    out={}
    pairwise0={}
    for mode in MODES:
        g=mat[0]-center(mode)
        rows=submitted[mode]
        assert len(rows)==456
        decoded=[]
        err=0.
        tally=defaultdict(Counter)
        cursor=0
        for m,j in test:
            ref=origins[m,j]
            actual=ref["truth"]
            allhits,half,unres=0,0,0
            preds=[]
            width=[]
            for v in V:
                a=refs(m,j,v)[mode]
                val=[]
                for p in range(4):
                    row=rows[cursor]
                    cursor+=1
                    assert row[:4]==[m,j,v,p]
                    off=xs[m,j,v,p]-a-g
                    signed=(common*common).sum(axis=1)-2*(common@off)
                    err=max(err,float(np.max(abs(signed-row[4]))))
                    np.testing.assert_allclose(signed,row[4],atol=2e-8,rtol=1e-9)
                    assert choice(signed)==choice(row[4])
                    val.append(signed)
                preds.append([choice(vv) for vv in val])
                if mode=="raw":
                    assert preds[-1]==ref["single"][V.index(v)],(m,j,v,level)
                allhits+=sum(p==i for i,p in enumerate(preds[-1]))
                unres+=preds[-1].count(None)
                half+=sum(choice(val[i][1:3])==i-1 for i in (1,2))
                differences=[]
                for a1,b1 in combinations(range(4),2):
                    left=val[a1][b1]-val[a1][a1]
                    right=val[b1][a1]-val[b1][b1]
                    differences.append((left+right)/2)
                    width.append(min(left,right))
                if mode=="raw":
                    pairwise0[m,j,v]=differences
                else:
                    np.testing.assert_allclose(differences,pairwise0[m,j,v],atol=2e-8,rtol=1e-9)
            ok=(preds[0][actual]==actual) if actual is not None else None
            decoded.append(dict(month=m,id=j,name=ref["name"],new=ref["new"],truth=actual,
                                guesses=preds, hits=allhits, min_margin=float(min(width)), half=half, ties=unres))
            for key in ("all",m,"unseen" if ref["new"] else "seen","in" if actual is not None else "out"):
                t=tally[key]
                t.update(items=1,all12=int(allhits==12),each=allhits,total=12,ties=unres,each2=half,
                         all6=int(half==6),total2=6,natural=int(bool(ok)),real=int(actual is not None))
                for r,b in zip(V,preds):
                    t[r]+=int(b==[0,1,2,3])
        out[mode]=dict(rows=decoded,max_error=err,summary=dict(tally))
    return out


def main():
    verify(ROOT/"同处遮名前.json")
    verify(ROOT/"参照封存.json")
    raw=read(ROOT/"前缀核对.json")
    titles=read(ROOT/"标题核对.json")
    labels=read(OLD/"分数核对.json")["labels"]
    sub=read(ROOT/"参照/ref.json")
    assert set(sub)==set(MODELS)
    out={}
    for k in MODELS:
        vectors=features(k,raw[k],labels)
        assert set(vectors)==set(sub[k])
        out[k]={h:grade(x,sub[k][h],titles[k][h],h) for h,x in vectors.items()}
        for m,rec in out[k]["16" if k=="smol" else "12"].items():
            print(k,m,*[rec["summary"]["all"][q] for q in ("all12","each","all6","each2","natural","ties")],
                  "unseen",rec["summary"]["unseen"]["all12"])
    return out


if __name__=="__main__":
    cli(main)
