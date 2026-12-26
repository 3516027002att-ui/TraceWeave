"""All visible decimal continuations, computed without paper metadata or task labels."""
from pathlib import Path
import sys,hashlib,json,re,collections,math,gzip
import numpy as np
B=Path(__file__).resolve().parent
K=('qwen','dec','bloom','smol')
P=B/'origins'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,data):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)
def encoded(data):return json.dumps(data,separators=(',',':'),allow_nan=False).encode('ascii')
def digest(d):return hashlib.sha256(encoded(d)).hexdigest()
def words(s):return re.findall(r'\w+',s)
def sets(seq):
    short={t.lower()for t in seq}
    long={t.lower()for t in seq if any(c.isalpha()for c in t) and (len(t)>=4 or (len(t)>=2 and t.isupper()))}
    return long,short
def doc(m,path):
    h=path.stem;assert sha(path)==h
    s=path.read_bytes().decode()
    a=B/'runs_new'/m/h;b=B/'reads_new'/m/h
    assert sha(a/'output.json')==read(a/'receipt.json')['files']['output.json']
    o=read(a/'output.json');u=read(b/'read.json')
    assert sha(b/'read.npz')==u['sha']
    with np.load(b/'read.npz',allow_pickle=False)as f:
        z,T,vc,aa,ae,W=[f[k]for k in ('z','T','vocab','a12','aend','word')]
    times={int(t):i for i,t in enumerate(T)};index={int(k):i for i,k in enumerate(vc)}
    ids=o['ids'];candidates=[];records=[];check=[];counts=collections.Counter()
    L=u['spans']
    offsets=o['offsets']
    for i,(a,b,kind,c,d,_)in enumerate(L):
        if kind!='num':continue
        digits={}
        for t in range(c,d+1):
            l,r=offsets[t]
            if a<=l<r<=b and re.fullmatch('[0-9]+',s[l:r]):
                assert l-a not in digits;digits[l-a]=t
        x,y=sets(words(s[:a])[-12:])
        by=collections.defaultdict(list)
        earlier=[]
        for j,left,right,last,fields,ctx in candidates:
            if last>=c:continue
            earlier.append(j)
            a1,b1=sets(ctx+words(s[right:a])[:12])
            strong=[len(x&a1),len(y&b1)]
            for length,r in fields.items():
                if length in digits and s[left:left+length]==s[a:a+length]:
                    by[length].append([j,left,r,ids[r],strong])
        for length,t in digits.items():
            if t==0:continue
            f=times[t-1]
            prefix=s[a:a+length];opts=[];plain=[]
            for j,left,r,token,strong in by[length]:
                plain.append([left,r,token])
                opts.append([j,token,float(z[f,index[token]]),float(aa[f,j]),float(ae[f,j]),float(W[i,j]),*strong])
            check.append([a,t,plain])
            counts.update(rows=1,offers=len(opts),empty=int(not opts),singleton=int(len(opts)==1),multiple=int(len(opts)>1),
                        options=len({k[1]for k in opts}))
            records.append([i,t,prefix,opts])
        candidates.append([i,a,b,d,digits,words(s[:a])[-12:]])
    assert counts['rows']==len(records)
    data=dict(triples=[len(check),counts['offers'],digest(check)],counts=dict(counts),rows=records)
    return data
def run(m,write):
    paths=sorted((B/'new/text').glob('*.txt'));assert len(paths)==158
    folder=P/m
    if write:folder.mkdir(parents=True)
    res={};count=collections.Counter()
    for path in paths:
        h=path.stem;data=doc(m,path);out=folder/(h+'.json.gz')
        raw=encoded(data)
        if write:
            with out.open('xb')as z:z.write(gzip.compress(raw,compresslevel=3,mtime=0))
        assert gzip.decompress(out.read_bytes())==raw
        count.update(data['counts']);res[h]=[sha(out),data['triples'],sha(B/'reads_new'/m/h/'read.json'),sha(B/'runs_new'/m/h/'receipt.json')]
    pin=dict(model=m,program=sha(Path(__file__)),readout=sha(B/'frozen.json'),plan=[sha(B/k)for k in ['origin_plan.md','origin_detail.md','new/output_plan.md']],totals=dict(count),results=res)
    if write:put(folder/'done.json',pin)
    assert read(folder/'done.json')==pin
    print(m,dict(count),sha(folder/'done.json')[:12],flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')
    for m in sys.argv[2:]or K:
        assert m in K
        run(m,sys.argv[1]=='write')
