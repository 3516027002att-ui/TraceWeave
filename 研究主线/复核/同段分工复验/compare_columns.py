"""Compare two sets of anonymous proposals. The first merge was incomplete.
Reconstruct both directly from score archives without accessing target assignments.
"""
from collections import Counter
from itertools import combinations, permutations
from check_choices import H, read, save, reserve, np, MARK
from stage_scores import sealed, digest


def rank_and_assign(x, doc):
    order = [sorted(range(len(r)), key=lambda i: (-r[i], i)) for r in x]
    opts = list(permutations(range(x.shape[1]), 2))
    rows = []
    offset = 0
    for g, p in enumerate(doc["p"]):
        end = offset + p.count(MARK)
        for i, j in combinations(range(offset, end), 2):
            a, b = order[i][0], order[j][0]
            if a == b:
                a, b = min(opts, key=lambda t: (-(x[i, t[0]] + x[j, t[1]]), t))
            rows.append([g, i, j, a, b])
        offset = end
    assert offset == len(order)
    return dict(ranks=order, offers=rows)


def difference(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == np.float64
    assert np.isfinite(a).all() and np.isfinite(b).all()
    distance = np.abs(a-b)
    return dict(size=a.size, changed=int((a!=b).sum()), maximum=float(distance.max(initial=0)))


def compare(x, y, doc):
    before, after = (rank_and_assign(t, doc) for t in (x,y))
    kinds = ("rank", "first", "three")
    shifts = {k: [] for k in kinds}
    for i,(a,b) in enumerate(zip(before["ranks"],after["ranks"],strict=True)):
        for k,v in zip(kinds,[a!=b,a[0]!=b[0],set(a[:3])!=set(b[:3])],strict=True):
            if v:
                shifts[k].append(i)
    pairs = []
    for a,b in zip(before["offers"],after["offers"],strict=True):
        assert a[:3]==b[:3]
        if a!=b:
            pairs.append([a,b])
    return dict(values=difference(x,y), rows=shifts, different_offers=pairs,
                before=before, after=after)


def rank_vote(x):
    # Conservative rank over all row-column cells of one paper, tied at 1e-8.
    values = sorted(x.ravel())
    from bisect import bisect_left
    return np.array([1.0/(12+len(values)-bisect_left(values,v-1e-8))
                     for v in x.ravel()]).reshape(x.shape)


def main():
    for n in ("合并异常","同文核验前","原位分数封存","距离分数封存","同文距离封存","输入封存"):
        sealed(H/(n+".json"))
    for n in ("同文距离核对","距离分数核对"):
        assert read(H/(n+".json"))["weights"]==60828
    a,b=H/"距离分数", H/"同文距离"
    w=digest(a/"weights.json")
    assert w==digest(b/"weights.json")
    pack=read(H/"qwenpack.json")
    dup=[(k,i,j) for k,d in pack.items() for i,j in combinations(range(len(d["f"])),2)
         if d["f"][i]==d["f"][j]]
    assert dup==[("t08",6,8)]
    tested=Counter()
    affected={}
    with np.load(a/"distance.npz") as prev, np.load(b/"distance.npz") as post, np.load(H/"原位分数/scores.npz") as main_scores:
        assert set(prev.files)==set(post.files) and len(prev.files)==6*33
        for k,d in pack.items():
            reserve()
            for layer in ("0","12"):
                for word in "Huw":
                    key=k+"_"+word+"_"+layer
                    x,y=prev[key],post[key]
                    delta=difference(x,y)
                    if k!="t08" or layer=="0":
                        assert x.tobytes()==y.tobytes(),key
                        tested["identical_arrays"]+=1
                        tested["identical_entries"]+=x.size
                    if k!="t08":
                        continue
                    maxdiff=lambda t:float(np.abs(t[:,6]-t[:,8]).max(initial=0))
                    assert maxdiff(y)<=1e-12,(key,maxdiff(y))
                    row=affected[key]=dict(scores=delta, duplicate_max=[maxdiff(x),maxdiff(y)])
                    if word=="H":
                        continue
                    base=main_scores[k+"_b_T"]
                    old,new=rank_vote(x),rank_vote(y)
                    row["vote"]=difference(old,new)
                    row["raw"]=compare(x,y,d)
                    row["fused"]=compare(base+old,base+new,d)
                    print(key,row["duplicate_max"],row["vote"]["changed"])
                    for typ in ("raw","fused"):
                        s=row[typ]
                        print(typ,{m:len(v) for m,v in s["rows"].items()},len(s["different_offers"]))
    assert tested["identical_arrays"]==32*6+3
    save("同文前后比较",dict(weights_sha256=w, comparisons=dict(tested), t08=affected,
        scope="before reconstructed directly from original scores, after reconstructed from grouped scores, offers registered for raw only"))
    print(dict(tested))


if __name__=="__main__":
    assert __debug__
    main()
