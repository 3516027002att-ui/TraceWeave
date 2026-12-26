"""Reconstruct parent readout from raw NPZ and fixed prefix locations. No forward calls."""
from check_tree import ROOT, BATCH, OLD, V, np, read, verify, Counter, cli, MODELS
from check_grid import tails
from itertools import combinations
from collections import defaultdict

EPS = 1e-8
PAIRS = list(combinations(range(4),2))


def cosine(x,y):
    den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/den) if den else 0.


def read_features(k,labels,d):
    ix = {q[:4] if isinstance(q,tuple) else tuple(q[:4]): q[-1] for q in d["records"]}
    loc=defaultdict(list)
    result=defaultdict(dict)
    for key,a in ix.items():
        m,j,r,p=key
        if p not in labels or (m<"2025" and r!="B"):
            continue
        loc[a["batch"]].append((key,a))
    for batch,requests in loc.items():
        doc=read(BATCH/k/(batch+".json"))
        with np.load(BATCH/k/(batch+".npz")) as data:
            for h in data.files+["pos"]:
                vectors=data[h].astype(float) if h!="pos" else None
                for (m,j,r,p),a in requests:
                    left,right,s,t=doc["refs"][a["row"]]
                    assert a["pos"]==[left,right]
                    key=(m,j,r,labels.index(p))
                    assert key not in result[h]
                    result[h][key]=np.array([float(left)]) if h=="pos" else vectors[s:t].sum(axis=0)/(t-s)
    return ix, result


def check(k,ref,base,raw,provided):
    labels=ref["labels"]
    ix, features=read_features(k,labels,raw)
    assert set(features)==set(provided)
    row={(u["month"],u["id"]):u for u in ref["units"] if u["month"]>"2024-06"}
    training={key for key in row if key[0]<"2025"}
    def name(key):return ref["names"][row[key]["indices"][0]]
    known={name(key) for key in training}
    test=sorted(set(row)-training)
    assert len(test)+len(training)==82
    out={}
    for h,feats in features.items():
        centers=np.stack([np.mean([feats[m,j,"B",p] for m,j in sorted(training)],axis=0) for p in range(4)])
        assert len(feats)==4*(len(training)+3*len(test))
        claimed=provided[h]
        assert [x[:3] for x in claimed]==[[m,j,v] for m,j in test for v in V]
        tally=defaultdict(Counter)
        err=0.
        records=[]
        for (m,j) in test:
            u=row[m,j]
            new=name((m,j)) not in known
            all_choices=[]
            all_sign=[]
            whole_same=True
            for rr,v in enumerate(V):
                x=np.stack([feats[m,j,v,p] for p in range(4)])
                z=claimed[len(records)*3+rr][3]
                scores=[]
                wins=np.zeros((4,4),dtype=int)
                matched=tails(ix[m,j,v,labels[1]],ix[m,j,v,labels[2]])
                whole_same &= matched
                for n,(a,b) in enumerate(PAIRS):
                    diff=centers[a]-centers[b]
                    mid=(centers[a]+centers[b])/2
                    values=[cosine(x[a]-x[b],diff),cosine(x[a]-mid,diff),cosine(x[b]-mid,diff)]
                    err=max(err,float(np.max(abs(np.array(values)-z[n]))))
                    scores.append(values[0])
                    for q in range(4):
                        value=cosine(x[q]-mid,diff)
                        if abs(value)>EPS:wins[q,a if value>0 else b]+=1
                # Verify sign choices via direct squared-distance contrasts, allowing ties.
                dist=((x[:,None,:]-centers[None,:,:])**2).sum(axis=-1)
                choices=[]
                for n,win in enumerate(wins):
                    pred=int(np.argmax(win)) if max(win)==3 else None
                    if pred is not None:
                        assert abs(dist[n,pred]-min(dist[n]))<1e-8
                    choices.append(pred)
                all_choices.append(choices)
                all_sign.append(scores)
            assert whole_same
            right=[sum(a==i for i,a in enumerate(v)) for v in all_choices]
            good=[[a>EPS for a in t] for t in all_sign]
            equal=[g[PAIRS.index((1,2))] for g in good]
            common=u["names"][0] in labels
            actual=labels.index(u["names"][0]) if common else None
            did=all_choices[0][actual] if common else None
            correct=common and did==actual
            tags=["all",m,"unseen" if new else "seen","in" if common else "outside"]
            for tag in tags:
                t=tally[tag]
                t["items"]+=1
                t["four_single"]+=int(min(right)==4)
                t["single_hits"]+=sum(right)
                t["single_total"]+=12
                t["single_ties"]+=sum(v.count(None) for v in all_choices)
                t["same_two"]+=int(all(equal))
                t["same_two_count"]+=sum(equal)
                t["same_two_den"]+=len(equal)
                t["six_paired"]+=int(all(all(a) for a in good))
                t["paired_hits"]+=sum(sum(a) for a in good)
                t["paired_total"]+=18
                t["paired_ties"]+=sum(abs(y)<=EPS for a in all_sign for y in a)
                t["single_A_four"]+=int(right[0]==4)
                t["paired_A_six"]+=int(all(good[0]))
                t["actual_n"]+=int(common)
                t["actual_right"]+=int(correct)
                t["actual_pair_single"]+=sum(v[1:3]==[1,2] for v in all_choices)
            records.append(dict(month=m,id=j,name=name((m,j)),new=new,truth=actual,
                                single=all_choices,paired=all_sign,actual_right=correct if common else None))
        assert err<2e-9, (k,h,err)
        if h=="pos" or h=="0":
            assert tally["all"]["same_two_count"]==0
        out[h]=dict(max_diff=err,summary=dict(tally),rows=records)
        if h in ("12","16","pos"):
            print(k,h,dict(tally["all"]),round(err,10))
    return out


def main():
    verify(ROOT/"读标题前.json")
    verify(ROOT/"读标题封存.json")
    ref=read(OLD/"分数核对.json")
    raw=read(ROOT/"前缀核对.json")
    given=read(ROOT/"读标题/readout.json")
    assert set(given)==set(MODELS)
    return {k:check(k,ref,None,raw[k],given[k]) for k in MODELS}


if __name__=="__main__":
    cli(main)
