"""Single released railway paragraph. Compare cached readouts with fixed text controls."""
from pathlib import Path
from difflib import SequenceMatcher
import argparse, json, os, re
from use_pair import ROOT, verify, read, sha, average, unit, dot, classify

BASE, TAIL="原位续接","移位续接"
TARGET=[4,19]
OUTPUT=ROOT/"两处标记读数.json"
TOKENIZER=Path("D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json")


def tabulate(rows):
    assert len(rows)==2 and all(len(r)==24 for r in rows)
    picks=[[i for i,w in enumerate(r) if max(r)-w <= 1e-8] for r in rows]
    a,b=TARGET
    margins=[rows[0][a]-rows[0][b],rows[1][b]-rows[1][a]]
    ranks=[1+sum(v>r[t]+1e-8 for v in r) for t,r in zip(TARGET,rows)]
    return dict(margin=margins,D=sum(margins),sign=classify(sum(margins)),ranks=ranks,top=picks,scores=rows)


def words(s):
    return re.findall("[a-z0-9]+",s.replace("[REF]"," ").lower())


def controls(queries,caps):
    cap=[words(s) for s in caps]
    q=[words(s) for s in queries]
    return dict(overlap=tabulate([[len(set(x)&set(y)) for y in cap] for x in q]),
                match=tabulate([[SequenceMatcher(None,x,y,autojunk=False).find_longest_match().size for y in cap] for x in q]))


def read_entries(folder, indices, hashes, layout):
    for f in ("pack.json","tap.json","qwen.json"):
        verify(folder,folder+"/"+f,hashes)
    if folder==TAIL:
        verify(folder,folder+"/move.json",hashes)
        movement=read(folder+"/move.json")
    tap=read(folder+"/tap.json")
    assert (tap["dim"],tap["dtype"])==(1024,"float32")
    assert len(tap["offsets"])==len(layout)+1 and tap["offsets"][565:567]==[61691,61758]
    assert read(folder+"/qwen.json")["hashes"]["pack.json"]==hashes[folder+"/pack.json"]
    states={}
    for layer in (0,12):
        name=f"qwen-h{layer}.bin"
        path=folder+"/"+name
        verify(folder,path,hashes)
        assert hashes[path]==tap["sha256"][name]
        assert (ROOT/path).stat().st_size==tap["offsets"][-1]*4096
        states[layer]=[]
        with (ROOT/path).open("rb") as f:
            for ix in indices:
                start,end=tap["offsets"][ix:ix+2]
                f.seek(4096*start)
                buf=f.read(4096*(end-start))
                assert len(buf)==4096*(end-start)
                order=list(range(end-start))
                if folder==TAIL:
                    orig=movement[ix]["order"]
                    assert sorted(orig)==order
                    if ix==565:
                        assert orig[-6:]==[3,4,5,61,62,63] and orig[:-6]==sorted(orig[:-6])
                        order=[orig.index(i) for i in order]
                    else:
                        assert orig==order
                states[layer].append([memoryview(buf)[4096*i:4096*(i+1)].cast('f') for i in order])
    return states


def analyze():
    docs=read(BASE+"/pack.json")
    rows=[(k,t,i) for k,v in docs.items() for t in ("p","f") for i in range(len(v[t]))]
    d=docs["t08"]
    text=d["p"][22]
    cap=d["f"]
    ix=[rows.index(("t08","p",22))]+[rows.index(("t08","f",i)) for i in range(len(cap))]
    assert len(ix)==25 and [ix[0],ix[5],ix[20]]==[565,570,585]
    hashes={n:sha(n) for n in ["两处标记先看到什么.md","cached_sources.py","use_pair.py","原文范围与用途.json"]}
    assert read("原文范围与用途.json")["locations"]["t08"]["cols"]==TARGET
    cached={k:read_entries(k,ix,hashes,rows) for k in (BASE,TAIL)}
    assert cached[BASE][0]==cached[TAIL][0]
    assert cached[BASE][12][1:]==cached[TAIL][12][1:]
    assert hashes[BASE+"/pack.json"]==hashes[TAIL+"/pack.json"]
    hashes["tokenizer"]=sha(TOKENIZER)
    assert all(hashes["tokenizer"]==read(k+"/qwen.json")["hashes"]["tokenizer.json"] for k in cached)
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(TOKENIZER))
    tokens=[tok.encode(t,add_special_tokens=False) for t in [text,*cap]]
    assert [len(x.ids) for x in tokens]==[len(v) for v in cached[BASE][0]]
    # Repeated token IDs must produce the same input embedding, across all 25 entries.
    observed={}
    for ids,vs in zip(tokens,cached[BASE][0],strict=True):
        for word_id,v in zip(ids.ids,vs,strict=True):
            assert observed.setdefault(word_id,v)==v
    spans=tokens[0].offsets
    pieces=[text[a:b] for a,b in spans]
    assert "".join(pieces)==text
    assert [pieces[i].strip() for i in (3,4,5,10,16,54,61,62,63,66)]==[
        "[","REF","]","parameters",".","Results","[","REF","]","."]
    marks={3,4,5,61,62,63}
    bounds=[range(17),range(54,67)]
    sentences=["".join(pieces[i] for i in sub) for sub in bounds]
    terms=[[i for i in sub if i not in marks and any(c.isalnum() for c in pieces[i])] for sub in bounds]
    groups={"left":[[3],[61]],"REF":[[4],[62]],"right":[[5],[63]],"noun":[[10],[54]],"stop":[[16],[66]],"sentence":terms}
    out={"text":{"sentence":controls(sentences,cap),"noun":controls([pieces[10],pieces[54]],cap)},
         "hashes":hashes,"groups":groups,"sentences":sentences,"tokens":pieces,"order":TARGET,
         "positions":ix,"caps":cap,"cache":{}}
    for folder,data in cached.items():
        res=out["cache"][folder]={}
        for layer,values in data.items():
            paragraph=values[0]
            labels=[unit(average(v,range(len(v)))) for v in values[1:]]
            tab=res[str(layer)]={}
            for name,sets in groups.items():
                q=[unit(average(paragraph,idx)) for idx in sets]
                tab[name]=s=tabulate([[dot(v,w) for w in labels] for v in q])
                delta=dot([a-b for a,b in zip(*q)], [a-b for a,b in zip(labels[4],labels[19])])
                assert abs(s["D"]-delta)<1e-12
                if layer==0 and name in ("left","REF","right","stop"):
                    assert s["D"]==0
    return out


if __name__=="__main__":
    assert __debug__
    cli=argparse.ArgumentParser()
    cli.add_argument("--make",action="store_true")
    args=cli.parse_args()
    out=analyze()
    if args.make:
        with OUTPUT.open("x",encoding="utf8") as f:
            json.dump(out,f,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    assert out==read(OUTPUT)
    for name,rows in out["text"].items():
        for k,x in rows.items():
            print(name,k,x["margin"],x["ranks"],x["top"])
    for folder,bylayer in out["cache"].items():
        for layer,v in bylayer.items():
            if layer=="0" and folder==TAIL:
                continue
            for k,x in v.items():
                print(folder,layer,k,round(x["D"],6),[round(g,5)for g in x["margin"]],x["ranks"],x["top"])
