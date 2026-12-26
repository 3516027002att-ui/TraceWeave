"""独立提取旋转后的文字框和边界。只给表格所在的七页。"""
from pathlib import Path
import argparse, sys, re, unicodedata, json, hashlib
import pymupdf
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"气候图例"))
from prepare_fig import sha, DIG, read


def build(folder):
    f=folder/"WGI_TS.pdf"
    assert sha(f)==DIG["WGI_TS"]
    payload={}
    with pymupdf.open(f) as d:
        for number in range(90,97):
            page=d[number-1]
            def rect(x):
                return [round(v,3) for v in pymupdf.Rect(x)*page.rotation_matrix]
            rows=[[i,unicodedata.normalize("NFKC",w[4]),rect(w[:4])] for i,w in enumerate(page.get_text("words"))]
            lines=[]
            for p in page.get_drawings():
                r=rect(p["rect"])
                if p["color"] is not None and (r[2]-r[0]<1 or r[3]-r[1]<1):
                    lines.append(r)
            payload[str(number)]=dict(words=rows,lines=lines)
    return payload


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("--dir",type=Path)
    a=ap.parse_args()
    q=build(a.folder)
    raw=json.dumps(q,ensure_ascii=False,separators=(",",":")).encode()
    print(hashlib.sha256(raw).hexdigest())
    for k,s in q.items():
        print(k,len(s["words"]),len(s["lines"]))
    if a.dir:
        with (a.dir/"table.json").open("xb") as o:
            o.write(raw)
