"""Independently check prefix inputs, captured states, token probabilities and prototype readouts."""
from pathlib import Path
import sys
from collections import Counter
import hashlib

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "同组子项"
sys.path.insert(0, str(OLD))
from verify_passes import data, cli, MODELS, base, folder, Tokenizer, np
from make import read, sha, verify
from check_scores import recalc
from grade import arg

CASES = ROOT / "实现/cases.json"
BATCH = ROOT / "执行"
V = "ABC"


def inputs():
    for x in ["实现前", "实现封存", "执行前", "执行封存", "算分前", "算分一封存", "续算前", "算分二封存"]:
        verify(ROOT / (x + ".json"))
    g, docs = data()
    ref = read(OLD / "分数核对.json")
    cases = read(CASES)
    names = ref["labels"]
    assert names == g["classes"] and len(names) == 4
    lookup = {tuple(t): i for i, t in g["index"].items()}
    units = {(r["month"], r["id"]): r for r in ref["units"] if r["month"] > "2024-06"}
    assert len(units) == 82
    # Rebuild using the stored offsets of the perturbed parent; do not use the original generator.
    expected = {}
    for (m, j), u in units.items():
        assert ref["rows"][u["indices"][0]] == [m, j+1]
        for r, src in zip(V, u["names"], strict=True):
            d = docs[lookup[m, r]]
            z = {k:(a,b) for k,a,b in d["spans"]}
            a, b = z[j]
            c, e = z[j+1]
            s = d["text"]
            assert s[a:b] == src and s[c:e].lower() == ref["names"][u["indices"][0]]
            last = (s + "\n").index("\n", e)
            for p in set(names + ["Category", u["names"][0]]):
                delta = len(p) - (b-a)
                expected[m,j,r,p] = [s[:a]+p+s[b:last], c+delta, e+delta]
            if r == "A":
                expected[m,j,"I",""] = [s[c-1:last],1,e-c+1]
    assert list(cases) == [f"{n:03}" for n in range(37)]
    for code, batch in cases.items():
        assert batch and len({(m,r) for m,_,r,*_ in batch}) == (12 if code == "036" else 1)
        for m,j,r,p,*body in batch:
            assert expected.pop((m,j,r,p)) == body
    assert not expected and sum(map(len, cases.values())) == 1318
    return cases, docs, lookup, units, ref


def archive(k, ix, tk, docs, layers):
    path = OLD / "执行" / k / ix
    item = read(path.with_suffix(".json"))
    assert sha(path.with_suffix(".npz")) == item["arrays"]
    enc = tk.encode(docs[ix]["text"], add_special_tokens=False)
    ixmap = {n: i for i,n in enumerate(item["obs"])}
    assert [enc.ids[i] for i in item["obs"]] == item["ids"]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as t:
        mat = {h:t[str(h)] for h in layers}
    out = {}
    for j, _, _, l, r, *_ in item["refs"]:
        take = [ixmap[o] for o in range(l,r)]
        out[j] = (enc.ids[:r], l, np.array(item["lp"])[take], {h:m[take].astype(float) for h,m in mat.items()})
    return out


def compare(k, cases, docs, lookup, units, ref, old_scores):
    path = folder(k)
    tk = Tokenizer.from_file(str(path / "tokenizer.json"))
    sub = ("算分一" if k in ("dec","qwen") else "算分二")
    computed = read(ROOT / sub / (k+".json"))
    labels = ref["labels"]
    assert computed["labels"] == labels and computed["train"] == ref["train"]
    assert list(computed["batches"]) == list(cases)
    layers = [0,1,16,32] if k == "smol" else [0,1,12,24]
    header = dict(key=k, layers=layers, revision=base.FOLDERS[k], weight=base.HASH[k],
                  core=sha(ROOT.parent / "four_readers.py"), script=sha(ROOT / "runner.py"),
                  tokenizer=sha(path / "tokenizer.json"), config=sha(path / "config.json"), input=sha(CASES))
    sources = {m:archive(k, lookup[m,"B"], tk, docs, layers) for m in ["2024-04","2024-05"]}
    train = {h:np.stack([sources[m][j][3][h].mean(0) for m,j in ref["rows"][:19]]) for h in layers}
    y = np.array(ref["train"])
    assert len(y) == 19
    diag, trees = [], []
    gaps = Counter()
    tally = Counter()
    signatures = {}
    tokenmap = {}
    for ix,batch in cases.items():
        prefix = BATCH / k / ix
        d = read(prefix.with_suffix(".json"))
        assert d["g"] == ix and all(d[n] == z for n,z in header.items())
        assert d["min_free"] >= 1750 and d["peak"] <= 800
        assert sha(prefix.with_suffix(".npz")) == d["arrays"]
        lp = np.array(d["lp"])
        assert len(lp) == len(d["obs"]) == len(d["ids"]) and np.isfinite(lp).all() and max(lp) <= 1e-6
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as t:
            assert list(t.files) == list(map(str,layers))
            mat = {h:t[str(h)] for h in layers}
        for v in mat.values():
            assert v.shape == (len(lp),train[0].shape[1]) and v.dtype == np.float32 and np.isfinite(v).all()
        for tid, val in zip(d["ids"],mat[0],strict=True):
            assert np.array_equal(tokenmap.setdefault(tid,val.copy()),val)
        rec = computed["batches"][ix]
        assert set(rec["scores"]) == set(map(str,layers)) and len(rec["nll"]) == len(batch)
        vals = {}
        for h in layers:
            x = np.stack([mat[h][s:t].astype(float).mean(0) for _,_,s,t in d["refs"]])
            vals[h] = recalc(x,train[h],y)[0]
            error = float(np.max(abs(vals[h]-np.array(rec["scores"][str(h)]))))
            gaps["score_recompute"] = max(gaps["score_recompute"],error)
            assert error < 2e-10
        m0,_,r0,*_ = batch[0]
        if r0 in V:
            old = archive(k, lookup[m0,r0], tk, docs, layers)
        nodes = {}
        cursor = 0
        naive = 0
        for a, (row,mark) in enumerate(zip(batch,d["refs"],strict=True)):
            m,j,r,p,text,b,e = row
            l,w,s,t = mark
            enc = tk.encode(text,add_special_tokens=False)
            assert tk.decode(enc.ids,skip_special_tokens=False) == text
            assert [n for n,(u,v) in enumerate(enc.offsets) if u<e and b<v] == list(range(l,w))
            assert t-s == w-l > 0 and cursor == s and l>0 and d["ids"][s:t] == enc.ids[l:w]
            assert abs(rec["nll"][a]+float(lp[s:t].mean())) < 1e-10
            cursor = t
            naive += w
            # Independent rolling prefix digest reconstructs branch identity including root.
            digest = hashlib.sha256()
            for o,token in enumerate(enc.ids[:w]):
                digest.update(token.to_bytes(4,"little"))
                node = nodes.setdefault(digest.digest(),len(nodes))
                if o >= l:
                    assert node == d["obs"][s+o-l]
            u = units[m,j]
            tid = enc.ids[l:w]
            start = text.rfind("\n",0,b-1)+1
            over = [text[enc.offsets[l][0]:b],text[e:enc.offsets[w-1][1]]]
            assert not over[1], (k, m, j, over)
            assert (m,j,r,p) not in signatures
            tail = None
            if r in V:
                cut = start+len(p)
                assert text[start:cut] == p
                left = next(h for h,(_,end) in enumerate(enc.offsets) if end>start)
                right = next(h for h,(beg,_) in enumerate(enc.offsets) if beg>=cut)
                tail = [left,right,enc.ids[right:w],enc.offsets[right][0]-cut]
            signatures[m,j,r,p] = dict(pos=[l,w], ids=tid, prefix=digest.hexdigest(), tail=tail,
                                        extra=over, batch=ix, row=a)
            if r=="I" or p!=u["names"][V.index(r)]:
                continue
            ids, start_old, lp0, raw = old[j+1]
            assert start_old == l and enc.ids[:w] == ids
            dev = dict(month=m,parent=j,r=r, count=t-s, logp=float(np.max(abs(lp[s:t]-lp0))),
                       prob=float(np.max(abs(np.exp(lp[s:t])-np.exp(lp0)))), layers={})
            for h in layers:
                vec = mat[h][s:t].astype(float)
                rel = np.linalg.norm(vec-raw[h],axis=1)/np.maximum(1e-30,np.linalg.norm(raw[h],axis=1))
                original = np.array(old_scores[f"{k}.{r}.{h}.mean"][u["indices"][0]])
                dev["layers"][str(h)] = dict(relative=float(max(rel)),
                    score=float(max(abs(vals[h][a]-original))),flip=arg(vals[h][a])!=arg(original))
            diag.append(dev)
        assert len(nodes)==d["count"]<=3300 and cursor==len(lp)
        trees.append(dict(batch=ix, naive=naive, nodes=len(nodes), observed=cursor, seconds=d["seconds"],
                          peak=d["peak"],free=d["min_free"],bytes=d["weight_bytes"]))
    assert len(diag)==246 and len(signatures)==1318
    for z in diag:
        for field in ["logp","prob"]:
            gaps[field]=max(gaps[field],z[field])
        for h,err in z["layers"].items():
            for field in ["relative","score"]:
                gaps[field+h]=max(gaps[field+h],err[field])
            tally["flip"+h]+=int(err["flip"])
    summary = {a:sum(x[a] for x in trees) for a in ["naive","nodes","observed","seconds","bytes"]}
    summary.update(gaps)
    summary.update(tally)
    summary.update(peak=max(x["peak"] for x in trees),free=min(x["free"] for x in trees))
    print(k,summary)
    return dict(summary=summary, trees=trees,diagonal=diag,records=[[*q,v] for q,v in signatures.items()])


def main():
    a = inputs()
    [receipt] = BATCH.glob("batch-*.json")
    b = read(receipt)
    assert b["concurrency"]==2 and not b["waiting"] and not b["stopped"]
    assert sorted(e[0] for e in b["events"] if e[1:3]==["finish",0])==sorted(MODELS)
    assert all(e[2] == list(a[0]) for e in b["events"] if e[1]=="start")
    ref = read(OLD / "类分数/similarities.json")["scores"]
    return dict(batch=b, **{k:compare(k,*a,ref) for k in MODELS})


if __name__=="__main__":
    cli(main)
