"""Split Project Gutenberg originals at registered line boundaries."""
from pathlib import Path
import re, hashlib, json, sys, argparse
P=Path(__file__).resolve().parent
def load(f):return json.loads((P/f).read_bytes())
def verify(f):
    for rel,h in load(f+'.json')['files'].items():assert hashlib.sha256((P/rel).read_bytes()).hexdigest()==h,rel
def extract():
    verify('取件前');verify('原件封存')
    files={}
    for r in load('原件/source.json'):
        if r['status_code']!=200:continue
        raw=(P/'原件'/r['file']).read_bytes()
        assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256']
        files[r['file']]=raw.decode('utf-8-sig').splitlines()
    a,b=files['liberty.txt'],files['papers.txt']
    assert a[997]=='CHAPTER II.' and a[2300].startswith('We have now recognised') and a[2396]=='FOOTNOTES:'
    assert b[1796]=='FEDERALIST No. 10' and b[2096]=='PUBLIUS'
    out={}
    for k,x,lo,hi in [('first',a,1003,2298),('second',b,1808,2095),('tail',a,2301,2396)]:
        d={};ix=[]
        for i in range(lo,hi+1):
            t=x[i-1].strip()
            if not t:continue
            if i==lo or not x[i-2].strip():
                ix.append([i,i]);d[str(len(ix))]=t
            else:
                ix[-1][1]=i;d[str(len(ix))]+=' '+t
        out[k+'.json']=d
        out[k+'_lines.json']=ix
    return out
def handle(fn):
    app=argparse.ArgumentParser()
    group=app.add_mutually_exclusive_group(required=True)
    group.add_argument('--out',action='store_true');group.add_argument('--check',action='store_true')
    args=app.parse_args()
    for path,z in fn().items():
        if args.check:assert load(path)==z
        else:
            with (P/path).open('x',encoding='utf8') as fp:json.dump(z,fp,ensure_ascii=False,indent=1,allow_nan=False)
        print(path,len(z),len(str(z)))
if __name__=='__main__':handle(extract)
