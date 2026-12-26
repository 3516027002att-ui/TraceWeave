"""Stage only frozen rows, embeddings and block zero weights locally. Never place weights in receipts."""
import sys,json
from stage_scores import H,TKN,read,sealed,digest,exclusive,lock,copy,validate_provider,Path
from check_choices import np,save,reserve

NAME="首块同文检查"
F=H/"原位续接"
I=H/(NAME+"输入.json")
A=H/(NAME+"前.json")
B=H/NAME


def prepare(first,target):
    assert not target.exists()
    sealed(H/"原位续接封存.json")
    sealed(H/"核验前总封存.json")
    sys.path.insert(0,str(F))
    import runner as r
    reserve()
    first_hash=read(F/"layers/b01.json")["output"]
    assert digest(first)==first_hash
    meta=read(F/"qwen.json")["hashes"]
    assert digest(TKN)==meta["tokenizer.json"]
    assert digest(F/"pack.json")==meta["pack.json"]
    for n in ("runner.py","four_readers.py"):assert digest(F/n)==meta[n]
    entries,_=r.load_entries(F/"pack.json",TKN)
    ids=r.make_batches(entries)[43]
    assert ids==list(range(553,579))
    tree=r.build_batch_tree([(entries[i],i)for i in ids])
    offsets=read(F/"tap.json")["offsets"]
    size=len(tree.ids)
    assert offsets[553]==60345 and size==1529
    def take(path):
        with path.open("rb")as f:
            f.seek(offsets[553]*4096)
            return np.fromfile(f,dtype="<f4",count=size*1024).reshape(size,1024)
    X=take(F/"qwen-h0.bin")
    Y=take(first)
    blobs=dict(emb=X,first=Y,tokens=tree.ids)
    binary,=TKN.parent.glob("*.safetensors")
    assert digest(binary)==meta[binary.name]==r.base.HASH["qwen"]
    with binary.open("rb")as inp:
        W=r.base.Weights(inp,"qwen")
        prefix=W.prefix+"layers.0."
        for k in W.meta:
            if k.startswith(prefix):blobs[k[len(prefix):]]=W(k[len(W.prefix):])
    assert np.array_equal(X[1470:1477],X[1490:1497])
    assert not np.array_equal(Y[1470:1477],Y[1490:1497])
    copy(H/"replay_first.py",target/"score.py")
    for f in ("runner.py","four_readers.py"):copy(F/f,target/f)
    copy(H/"guard.py",target/"guard.py")
    exclusive(target/"layout.json",json.dumps(tree.ranges).encode("utf8"))
    with (target/"frozen.npz").open("xb")as f:np.savez(f,**blobs)
    hashes={p.name:digest(p)for p in target.iterdir()}
    info=dict(inputs=hashes,source=first_hash,layout=tree.ranges,weights=meta[binary.name],
              original_batch=43,count=len(ids),first_row=553,tokens=len(tree.ids),start=offsets[553])
    exclusive(I,(json.dumps(info,indent=1)+"\n").encode("utf8"))
    lock(A,[H/"原位续接封存.json",H/"核验前总封存.json",I,H/(NAME+"前.md"),H/(NAME+".txt"),Path(__file__),H/"replay_first.py"])
    print("inputs",len(blobs),X.shape)


def collect(work):
    sealed(A)
    for path,h in read(I)["inputs"].items():assert digest(work/path)==h
    run=read(B/"run.json")
    validate_provider(run)
    assert run["spec_sha256"]==digest(H/(NAME+".txt"))
    for f in ("stdout.txt","error.txt","guard.json","trace.json","batch.npy","pair.npy","layout.json"):
        if (work/f).is_file():copy(work/f,B/f)
    lock(H/(NAME+"交回.json"),[A]+[p for p in B.iterdir()if p.is_file()])
    guard=read(B/"guard.json");print(guard)
    assert run["exit"]==guard["exit"]==0 and "reason" not in guard
    with np.load(work/"frozen.npz")as u:
        assert np.load(B/"batch.npy").tobytes()==u["first"].tobytes()
    check()


def check():
    sealed(H/(NAME+"交回.json"))
    t=read(B/"trace.json")
    assert t["batch"]["exact"]
    for key in ("batch","pair"):
        out=np.load(B/(key+".npy"))
        o,q=t[key]["start"]
        A1,A2=out[o:o+7],out[q:q+7]
        assert np.isfinite(out).all()
        changes=np.abs(A1-A2)
        assert float(changes.max())==t[key]["stages"][-1][2]
        if key=="batch":
            with np.load(F/"qwen.npz")as z:
                m=z["m1"][553:579]
                expected=np.asarray([out[i:j].astype(float).mean(0) for i,j,_ in read(B/"layout.json")])
                assert np.array_equal(expected,m)
        print(key,t[key]["differing"][:1],t[key]["stages"][-1],t[key]["sigmoid_witness"][:1])


if __name__=="__main__":
    assert __debug__
    {"prepare":prepare,"collect":collect,"--check":check}[sys.argv[1]](*map(Path,sys.argv[2:]))
