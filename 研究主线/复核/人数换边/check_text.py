"""Independently recover capacity, observed quantity and selection rule from every prompt."""
from pathlib import Path
from itertools import permutations, product
from collections import Counter
import re,sys,importlib.util
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'同组子项'))
from verify_passes import MODELS,Tokenizer,folder,read,sha,cli,verify,base,np
DATA=ROOT/'cases.json'
spec=importlib.util.spec_from_file_location('previous_check',ROOT.parent/'研究对象和样本/check_text.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
trace=old.trace
def validate():
    for s in ('登记','输入封存','造输入前'):verify(ROOT/(s+'.json'))
    assert sha(DATA)==sha(ROOT/'输入/cases.json')
    qs=(ROOT/'造输入.txt').read_text('utf8').splitlines()[-6:]
    earlier=(ROOT.parent/'研究对象和样本/输入.txt').read_text('utf8').splitlines()
    assert len(qs)==6 and all(q in earlier for q in qs)
    data=read(DATA)
    assert list(data)==[f'{i:03d}' for i in range(36)]
    n=Counter();profiles={}
    for k,rows in data.items():
        b,r=divmod(int(k),2)
        scale,j=divmod(b,6)
        caps,counts=[((10,18),(14,8)),((52,84),(73,41)),((10,18),(18,10))][scale]
        order=''.join(list(permutations('CMR'))[j])
        for ent,(c,m,q,u) in zip(rows,product(range(2),range(2),range(6),range(3)),strict=True):
            first,ix,tag,o,text,l,h=ent
            assert (first,ix,tag,o)==('pool',j,f'{scale}{j}{r}{c}{m}{q}{u}',order)
            assert len(text)==h and text[l:]==[':','yes','no'][u]
            lines=text.split('\n')
            assert len(lines)==5
            assert lines[0]=='The main analysis estimates a jump at 0.08. No record is used twice in a sample.'
            assert lines[-1]=='Question: '+qs[q]+' Answer:'+['',' yes',' no'][u]
            desc=dict(zip(order,lines[1:-1]))
            a,z=map(int,re.fullmatch(r'The entire right side pool consists of (\d+) records from 0\.08 up to but not including 0\.15 and (\d+) records at or above 0\.15\.',desc['C']).groups())
            size,n2=map(int,re.fullmatch(r'The main analysis takes (\d+) records from the right side pool\. A separate exercise takes (\d+) records\.',desc['M']).groups())
            assert a==caps[c] and z==caps[1-c] and (size,n2)==(counts[m],counts[1-m])
            methods=('the lowest readings','any available readings')
            assert desc['R']==f'For the main analysis, the rule is to take {methods[r]}, not {methods[1-r]}.'
            assert size<=a+z and n2<=a+z
            attainable=[h for h in range(z+1) if 0<=size-h<=a]
            if r==0:attainable=attainable[:1]
            yes={h>0 for h in attainable}
            tasks=[yes=={True},True in yes,len(yes)==2]
            addr=f'{c}{m}{r}'
            assert profiles.setdefault(addr,tasks)==tasks
            if not u:
                n['yes' if tasks[q%3] else 'no']+=1
    return data,dict(profiles=profiles,count=dict(n))
def inspect():
    data,stats=validate()
    out={'counts':stats}
    for k in MODELS:
        tk=Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
        got=[trace(tk,v) for v in data.values()]
        errors=[]
        for b in range(18):
            both=got[2*b][1]+got[2*b+1][1]
            for ix in range(18):
                if len(set(both[ix::18]))!=1:errors.append([b,ix])
        out[k]=dict(nodes=[v['nodes'] for v,_ in got],naive=sum(v['naive'] for v,_ in got),
                    maxnodes=max(v['nodes'] for v,_ in got),unequal=errors)
        print(k,sum(out[k]['nodes']),out[k]['maxnodes'],len(errors))
    print(stats)
    return out
if __name__=='__main__':cli(inspect)
