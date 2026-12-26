"""No labels: index signed decimal cells in each table and query exact integer complements."""
from collections import defaultdict
from pathlib import Path
from datetime import datetime,timezone
from invert import tokens,sha,read,write,inp,D
import sys
out=D/'complements.json'
lock=D/'complements.lock.json'
def dec(s):
    return tokens(s.replace('–','-'))
def scale_text(phrase,places):
    a,b=phrase.lstrip('+-').split('.')
    assert places>=len(b)
    return (-1 if phrase[0]=='-'else 1)*int(a+b.ljust(places,'0'))
def data(paras,objects):
    rows=sorted({z for p in paras for a,b,z in dec(p)})
    raw=[]
    for obj in objects:
        raw.append([(r,c,nums[0][2],not t.lstrip().startswith('('))for r,line in enumerate(obj)
                    for c,t in enumerate(line)if (nums:=dec(t))])
    places=max((len(s.partition('.')[2])for s in rows+[s for table in raw for r,c,s,k in table]),default=0)
    targets=sorted({scale_text(z,places)for z in rows})
    sources=[[(r,c,scale_text(s,places),k)for r,c,s,k in table]for table in raw]
    return targets,sources,places
def solve(table,target):
    counts=[[0,None]for _ in range(9)]
    pos=defaultdict(list)
    for r,c,v,h in table:
        pos[v].append((r,c,h))
    def add(idx,coord):
        bucket=counts[idx]
        bucket[0]+=1
        if bucket[1]is None or bucket[1]>coord:bucket[1]=coord
    for r,c,h in pos.get(target,[]):add(0,[r,c])
    for r,c,a,clean in table:
        for k,b in [(1,target-a),(5,a-target)]:
            for i,j,ok in pos.get(b,[]):
                if (r,c)==(i,j)or (k==1 and (r,c)>(i,j)):continue
                z=[r,c,i,j]
                add(k,z)
                if r==i:add(k+1,z)
                if c==j:
                    add(k+2,z)
                    if ok and clean:add(k+3,z)
    return counts
def produce():
    results=[]
    for ps,objects in read(inp):
        targets,tables,_=data(ps,objects)
        results.append([[solve(tab,t)for tab in tables]for t in targets])
    return results
def pins():
    assert sha(D/'sum.lock.json')=='b88068673c97a9706cc3e82869ff59cd18833852fa3f689061f0f5a6d28075e5'
    assert sha(inp)==read(D/'sum.lock.json')['files']['in.json']
    return {p.name:sha(p)for p in (Path(__file__),D/'invert.py',inp,D/'sum.lock.json')}
def sealed():
    assert read(lock)['inputs']==pins()and read(lock)['output']==sha(out)
    return read(out)
def compare(r):
    t=D.parent/'和差回指程序1'
    rec=read(t/'output/receipt.json')
    assert rec['source']==sha(t/'cue.py') and rec['inputs']=={'in.json':sha(inp)}
    assert rec['run']==sha(t/'run.json') and rec['output']==sha(t/'output/cues.json')
    assert not rec['extra']and rec['unchanged']and not rec['exit']
    v=read(t/'output/cues.json')
    n=0
    for d,(a,b) in enumerate(zip(r,v,strict=True)):
        for i,(c,e) in enumerate(zip(a,b,strict=True)):
            for j,(z,y) in enumerate(zip(c,e,strict=True)):
                assert z==y,(d,i,j,z,y)
                n+=9
    import json
    assert json.dumps(v)==json.dumps(r)
    print('matched docs/targets/cells',len(v),sum(map(len,v)),n)
if __name__=='__main__':
    assert __debug__
    mode,=sys.argv[1:]
    if mode=='seal':
        exp=pins()
        assert not out.exists() and not lock.exists()
        result=produce()
        write(out,result)
        write(lock,dict(utc=datetime.now(timezone.utc).isoformat(),inputs=exp,output=sha(out)))
        print(sha(lock),sha(out))
    elif mode=='check':
        r=sealed()
        assert produce()==r
        compare(r)
    elif mode=='compare':compare(sealed())
    else:raise ValueError(mode)
