"""匿名提议阶段。文件内按页取词，所有材料随机打散，用同一套匿名词号。"""
from pathlib import Path
from collections import Counter
import sys, re, json, unicodedata, argparse, random, hashlib
import pymupdf

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"遮住等级"))
from prepare import GRADE, TOKEN, sha, encode

FILES={
 "a":("WGI","37c9fa760757524c8d69630a89cecab9ebcacb66786970a3439da0619875e446"),
 "b":("WGI_TS","c353e4775bc502dc1523f74305d7c6ba78d2906c0e2caae4b88a35b11c6182ae"),
 "c":("WGIII","fdec68c55cbf64ddf2d65c468f9125c1111413fcc35aa01c94810e4548e6c778"),
 "d":("WGIII_TS","da3217d4ae3f3623e984f87e79c99670236c01da70b12dd7d46df284f604f4ba")
}


def read(p):
    return json.loads(p.read_bytes())


def build(src):
    for p,h in read(HERE/"开文前.json")["files"].items():
        assert sha(HERE/p)==h
    registry=[]
    meta={}
    for code,(name,h) in FILES.items():
        f=src/(name+".pdf")
        assert sha(f)==h
        counts=Counter()
        with pymupdf.open(f) as doc:
            for i,page in enumerate(doc):
                s=" ".join(unicodedata.normalize("NFKC",page.get_text()).replace(chr(7)," ").split())
                counts["pages"]+=1
                marks=list(GRADE.finditer(s))
                counts["terms"]+=len(marks)
                counts["with_terms"]+=int(bool(marks))
                for a,b in zip(marks,marks[1:]):
                    piece=s[a.end():b.start()]
                    toks=tuple(TOKEN.findall(piece.lower()))
                    if len(toks)<8:
                        counts["short"]+=1
                        continue
                    closed=(piece.startswith("). ") and piece.endswith(" (")
                            and re.match(r"^\)\.(?:\s|$)",s[b.end():]) is not None
                            and not re.search(r"(?<!\d)[.?!]|[.?!](?!\d)",piece[3:]))
                    registry.append((code,i+1,a.start(),a.end(),b.start(),b.end(),
                                     a[0].lower(),b[0].lower(),closed,toks))
                    counts['kept']+=1
        assert counts['kept']+counts['short']+counts['with_terms']==counts['terms']
        meta[code]=dict(counts)
    rng=random.Random(22121911)
    vocab=sorted({w for row in registry for w in row[-1]})
    rng.shuffle(vocab)
    vi={w:i for i,w in enumerate(vocab)}
    rng.shuffle(registry)
    seqs=[[vi[w] for w in x[-1]] for x in registry]
    meta['anonymous']=hashlib.sha256(encode(seqs)).hexdigest()
    meta['private']=hashlib.sha256(encode(registry)).hexdigest()
    return seqs,registry,meta


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--dir",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    seqs,registry,meta=build(a.source)
    print(meta)
    if a.dir:
        with (a.dir/"units.json").open("xb") as f:
            f.write(encode(seqs))
    if a.out:
        with a.out.open("x", encoding="utf8",newline="\n") as f:
            json.dump(meta,f,indent=1)
