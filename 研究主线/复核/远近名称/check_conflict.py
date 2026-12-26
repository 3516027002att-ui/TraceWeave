"""Validate all minimal conflict sets via the matrix powers and maximal avoiding families."""
from check_tree import ROOT, OLD, V, read, verify, cli, np, MODELS
from collections import Counter, defaultdict
from itertools import combinations
from functools import lru_cache

EPS=1e-8
MODES=["item","parent","previous","both","date","identity"]
def exact_lengths(w):
    # Shortest closed walks of length 2..4. To exclude a repeated 2-cycle at length 4,
    # split the four labels into opposite pairs and compare the two paths through distinct intermediates.
    a=np.array(w,dtype=float,copy=True)
    np.fill_diagonal(a,np.inf)
    two=np.min(a+a.T)/2
    left=np.min(a[:,:,None]+a[None,:,:],axis=1)
    three=np.min(left+a.T)/3
    four=min((a[0,q]+a[q,r]+a[r,s]+a[s,0])/4 for r in (1,2,3)
             for q in {1,2,3}-{r} for s in [6-r-q])
    return tuple(map(float,(two,three,four)))


def maximal_clean(n,bad):
    # A maximal avoiding set is the complement of a minimal transversal.
    covers={0}
    for ids in bad:
        edge=sum(1<<p for p in ids)
        z=set()
        for b in covers:
            if b&edge:z.add(b)
            else:z.update(b|(1<<i) for i in ids)
        kept=[]
        for m in sorted(z,key=int.bit_count):
            if not any(v&m==v for v in kept):kept.append(m)
        covers=set(kept)
    return [tuple(j for j in range(n) if not u&(1<<j)) for u in sorted(covers)]


def metadata(states,info,cases,labels):
    positions={(m,j,r,p):t for m,j,r,p,t in states["records"]}
    early={}
    for m,t in info["months"].items():
        u=None
        for g in t["groups"]:
            j=g["parent"]["id"]
            early[m,j]=u
            u=j
    def get(key):
        m,j,r=key
        ps=[positions[m,j,r,h] for h in labels]
        names={tuple(t["ids"]) for t in ps}
        assert len(names)==1
        assert all(x==ps[0]["ids"] for x in (t["ids"] for t in ps))
        u=positions[m,j,r,"Category"]
        text=cases[u["batch"]][u["row"]][4]
        lines=text.split("\n")
        assert lines[j].startswith("Category ") and lines[0].endswith(m[:4])
        parent=lines[j][len("Category "):]
        before=early[m,j]
        if before is None:
            prev=""
        else:
            t=lines[before]
            prev=(t.split(" increased $")[0] if " increased $" in t else t.split(" decreased $")[0])
            assert prev and prev!=t
        return dict(item=ps[0]["ids"], parent=parent,previous=prev,both=[parent,prev], date=m,
                    identity=[x["prefix"] for x in ps])
    return get


def main():
    verify(ROOT/"冲突前.json")
    verify(ROOT/"冲突封存.json")
    given=read(ROOT/"冲突/conflict.json")
    scores=read(ROOT/"参照/ref.json")
    grid=read(ROOT/"前缀核对.json")
    info=read(OLD/"groups.json")
    labels=info["classes"]
    cases=read(ROOT/"实现/cases.json")
    originals=read(OLD/"分数核对.json")
    grouped=defaultdict(list)
    for u in originals["units"]:
        if u["month"]>="2025":
            tag=originals["names"][u["indices"][0]]
            grouped[tag].extend([(u["month"],u["id"],r) for r in V])
    assert set(given)==set(MODELS) and len(grouped)==14
    out={}
    for k in MODELS:
        meta=metadata(grid[k],info,cases,labels)
        h="16" if k=="smol" else "12"
        raw={tuple(z[:4]):np.array(z[4]) for z in scores[k][h]["raw"]}
        assert len(raw)==456 and set(given[k])==set(grouped)
        summary=Counter()
        entries={}
        for tag,keys in grouped.items():
            g=given[k][tag]
            assert g["contexts"]==[list(q) for q in keys]
            records=[meta(q) for q in keys]
            n=len(keys)
            blocks=np.array([[raw[*q,i]-raw[*q,i][i] for i in range(4)] for q in keys])
            @lru_cache(None)
            def ev(s):
                if not s:return (float("inf"),)*3
                return exact_lengths(blocks[list(s)].min(axis=0))
            bad=[tuple(row[0]) for row in g["bad"]]
            assert bad==sorted(set(bad),key=lambda a:(len(a),a))
            failed={}
            for item in g["bad"]:
                s=tuple(item[0])
                assert 1<=len(s)<=4 and tuple(sorted(set(s)))==s
                np.testing.assert_allclose(ev(s),item[1:],rtol=2e-10,atol=1e-10)
                assert min(ev(s))<=EPS
                assert all(min(ev(q))>EPS for q in combinations(s,len(s)-1))
                failed[s]=next(i for i,d in enumerate(ev(s),2) if d<=EPS)
            # Independent completeness check. Every unlisted bad set would be covered by such a maximal subset.
            clean=maximal_clean(n,bad)
            assert all(min(ev(c))>EPS for c in clean)
            ids=[tuple(r["identity"]) for r in records]
            occurrence=[ids.index(q) for q in ids]
            reduced={tuple(sorted(occurrence[a] for a in group)) for group in bad}
            for i in range(n):
                assert np.max(abs(blocks[i]-blocks[occurrence[i]]))<1e-6
            # Check that every alias of every member has the same conflict signature.
            assert all(len(set(s))==len(s) and s in failed for s in reduced)
            for s in bad:
                for i in s:
                    for t,u in enumerate(occurrence):
                        if u==occurrence[i]:
                            assert tuple(sorted([t if y==i else y for y in s])) in failed
            summary["contexts"]+=n
            summary["unique_contexts"]+=len(set(ids))
            summary["maximal_checked"]+=len(clean)
            summary["names"]+=1
            summary["names_with_conflict"]+=bool(bad)
            for s in bad:
                summary["size"+str(len(s))]+=1
            for s in reduced:
                summary["unique_size"+str(len(s))]+=1
                summary["unique_size%d_classes%d"%(len(s),failed[s])]+=1
            cuts={}
            for t in MODES:
                left=[list(s) for s in sorted(reduced) if all(records[q][t]==records[s[0]][t] for q in s)]
                cuts[t]=left
                summary["miss_"+t]+=len(left)
                summary["names_miss_"+t]+=int(bool(left))
            entries[tag]=dict(contexts=[list(q) for q in keys],features=records,canonical=occurrence,
                              raw=len(bad),reduced=[list(s) for s in sorted(reduced)],passes=len(clean),missed=cuts)
        print(k,dict(summary))
        out[k]=dict(summary=dict(summary),entries=entries)
    return out


if __name__=="__main__":
    cli(main)
