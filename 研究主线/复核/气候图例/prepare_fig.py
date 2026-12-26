"""只交页内形状、颜色和嵌入的缩写，不交图注、点数解释、图例数字和第二图。"""
from pathlib import Path
import argparse, unicodedata, json, hashlib,re
import pymupdf

HERE=Path(__file__).resolve().parent
DIG={"WGI":"37c9fa760757524c8d69630a89cecab9ebcacb66786970a3439da0619875e446",
     "WGI_TS":"c353e4775bc502dc1523f74305d7c6ba78d2906c0e2caae4b88a35b11c6182ae"}


def sha(f):
    with f.open("rb") as u:
        return hashlib.file_digest(u,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def build(src):
    file=src/"WGI.pdf"
    assert sha(file)==DIG["WGI"]
    with pymupdf.open(file) as doc:
        pg=doc[9]
        out={"words":[], "paths":[]}
        for i,x in enumerate(pg.get_text("words")):
            w=unicodedata.normalize("NFKC",x[4])
            if re.fullmatch(r"[A-Z]{2,5}",w):
                out["words"].append([i,w,x[:4]])
        for i,x in enumerate(pg.get_drawings()):
            out["paths"].append([i,list(x["rect"]),x["type"],x["fill"],x["color"],
                                 "".join(a[0] for a in x["items"])])
    return json.loads(json.dumps(out))


def raw(src):
    return json.dumps(build(src),ensure_ascii=False,separators=(",",":")).encode()


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--dir",type=Path)
    a=p.parse_args()
    b=raw(a.source)
    obj=json.loads(b)
    print(hashlib.sha256(b).hexdigest(),len(obj['words']),len(obj['paths']))
    if a.dir:
        with (a.dir/"fig.json").open("xb") as f:
            f.write(b)
