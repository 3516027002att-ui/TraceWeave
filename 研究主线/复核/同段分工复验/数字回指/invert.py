"""Use only anonymous rows for proposals. Index by number and by row, never by target."""
from pathlib import Path
from datetime import datetime,timezone
import re,hashlib,sys,json
from bisect import bisect_left
from collections import defaultdict
from itertools import combinations
D=Path(__file__).resolve().parent
inp,src,out,lock=D/'in.json',D/'sealed.json',D/'index.json',D/'index.lock.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,data):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(data,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def tokens(s):
    # Find decimal parts by hand. If a signed start is inadmissible, try the unsigned start.
    out=[]
    digits='0123456789'
    for dot in [i for i,c in enumerate(s) if c=='.']:
        i,j=dot,dot+1
        while i>0 and s[i-1]in digits:i-=1
        while j<len(s)and s[j] in digits:j+=1
        if i==dot or j==dot+1 or (i and s[i-1]=='.'):continue
        if i and s[i-1]in '+−-' and (i==1 or s[i-2]not in digits+'.'):i-=1
        out.append([i,j,s[i:j].replace('−','-')])
    return out
def inventory(objects):
    rows,places=defaultdict(set),defaultdict(set)
    for c,sheet in enumerate(objects):
        for row,fields in enumerate(sheet):
            for i,cell in enumerate(fields):
                for lo,hi,t in tokens(cell):
                    rows[t].add((c,row))
                    places[t].add(c)
    return rows,places
def match(values,inv):
    rows,places=inv
    singles=set()
    for t in values:
        if len(places[t])==1:singles.update(places[t])
    multiple,adj=set(),set()
    for x,y in combinations(values,2):
        multiple |=places[x]&places[y]
        adj.update(i for i,_ in rows[x]&rows[y])
    assert adj<=multiple
    return [sorted(s)for s in (singles,multiple,adj)]
def solve(s,inv):
    texts=s.split('[REF]')
    starts=[];offset=0
    for word in texts[:-1]:
        starts.append(offset+len(word));offset=starts[-1]+5
    assert starts and offset+len(texts[-1])==len(s)
    occ=tokens(s)
    alloc=[[[] for _ in range(4)]for mark in starts]
    for ix,(a,b,z)in enumerate(occ):
        h=bisect_left(starts,a)
        assert not h or starts[h-1]+5<=a
        assert h==len(starts)or b<=starts[h]
        if h:alloc[h-1][1].append(ix)
        if h<len(starts):alloc[h][2].append(ix)
        nearest=h-1 if h and (h==len(starts)or a+b<=starts[h-1]+5+starts[h])else h
        alloc[nearest][0].append(ix)
        for v in alloc:v[3].append(ix)
    return [occ,[[[indices,*match({occ[x][2]for x in indices},inv)]for indices in m]for m in alloc]]
def produce():
    result=[]
    for paras,objects in read(inp):
        inv=inventory(objects)
        result.append([solve(s,inv)for s in paras])
    assert len(result)==33 and sum(len(a)for a in result)==408
    assert sum(len(m)for d in result for _,m in d)==637
    return result
def before():
    assert sha(src)=='721f0d898a927faaa1a04615dcbe314428b56ec22cd232c44aed91676351210f'
    assert sha(inp)=='efc534985b6056519bb21f47719ba96193ec0adf7418146f1214d0e2fca83ed0'
    return dict(anonymous=sha(inp),preparation=sha(src),audit=sha(Path(__file__)))
def sealed():
    assert read(lock)['inputs']==before() and read(lock)['output']==sha(out)
    return read(out)
def compare(r):
    target=D.parent/'数字回指程序1'
    rec=read(target/'output/receipt.json')
    assert rec['source']==sha(target/'cue.py') and rec['inputs']=={'in.json':sha(inp)}
    assert rec['run']==sha(target/'run.json') and rec['output']==sha(target/'output/cues.json')
    assert not rec['extra']and rec['unchanged']and not rec['exit']
    execdata=read(target/'output/cues.json')
    for i,(a,b) in enumerate(zip(r,execdata,strict=True)):
        for j,(c,d) in enumerate(zip(a,b,strict=True)):
            assert c==d,(i,j,c,d)
    assert json.dumps(r)==json.dumps(execdata)
    print('matched',len(r),sum(len(k)for k in r),sum(len(o)for d in r for o,_ in d),sum(len(m)*4*3 for d in r for _,m in d))
if __name__=='__main__':
    assert __debug__
    mode,=sys.argv[1:]
    if mode=='seal':
        inputs=before()
        assert not out.exists()and not lock.exists()
        write(out,produce())
        write(lock,dict(utc=datetime.now(timezone.utc).isoformat(),inputs=inputs,output=sha(out)))
        print('sealed',sha(lock),sha(out))
    elif mode=='compare':compare(sealed())
    elif mode=='check':
        a=sealed()
        assert produce()==a
        compare(a)
    else:raise ValueError(mode)
