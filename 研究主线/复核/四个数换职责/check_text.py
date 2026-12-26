"""Validate each role by parsing prompts and compare native bags including reused groups."""
from pathlib import Path
from itertools import combinations,permutations,product
from collections import Counter,defaultdict
import re,sys,importlib.util
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'同组子项'))
from verify_passes import MODELS,Tokenizer,folder,read,sha,cli,verify,base,np
DATA=ROOT/'cases.json'
spec=importlib.util.spec_from_file_location('prev',ROOT.parent/'研究对象和样本/check_text.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
trace=old.trace
prior=ROOT.parent/'人数换边'
orders=list(map(''.join,permutations('CMR')))
bags=[[41,52,73,84],[91,94,102,108]]
pairs=list(combinations(range(4),2))
blocks=[(d,p) for d in range(2) for p in range(6) if (d,p)!=(0,4)]
def origin(d,p,j,r):
    if (d,p)==(0,4):return True,12+2*j+r
    return False,12*blocks.index((d,p))+2*j+r
def validate():
    for f in ['造输入前','输入封存','登记']:verify(ROOT/(f+'.json'))
    verify(prior/'执行封存.json')
    verify(prior/'登记.json')
    qs=(prior/'造输入.txt').read_text('utf8').splitlines()[-6:]
    assert sha(DATA)==sha(ROOT/'输入/cases.json')
    data=read(DATA);reuse=read(prior/'cases.json')
    assert list(data)==['%03d'%i for i in range(132)]
    counts=Counter();dups=Counter()
    for d,p,j,r in product(range(2),range(6),range(6),range(2)):
        prev,ix=origin(d,p,j,r)
        batch=(reuse if prev else data)['%03d'%ix]
        for row,(c,m,q,u) in zip(batch,product(range(2),range(2),range(6),range(3)),strict=True):
            name,index,tag,order,text,l,h=row
            assert (name,index,order)==('pool',j,orders[j])
            assert tag==(f'1{j}{r}{c}{m}{q}{u}' if prev else f'{d}{p}{j}{r}{c}{m}{q}{u}')
            assert len(text)==h and text[l:]==[':','yes','no'][u]
            title,x,y,t,question=text.splitlines()
            assert title=='The main analysis estimates a jump at 0.08. No record is used twice in a sample.'
            assert question=='Question: '+qs[q]+' Answer:'+['',' yes',' no'][u]
            a=dict(zip(order,[x,y,t]))
            L,H=map(int,re.fullmatch(r'The entire right side pool consists of (\d+) records from 0\.08 up to but not including 0\.15 and (\d+) records at or above 0\.15\.',a['C']).groups())
            M,N=map(int,re.fullmatch(r'The main analysis takes (\d+) records from the right side pool\. A separate exercise takes (\d+) records\.',a['M']).groups())
            X,Y=('the lowest readings','any available readings')[::1-2*r]
            assert a['R']==f'For the main analysis, the rule is to take {X}, not {Y}.'
            vals=L,H,M,N
            assert sorted(vals)==bags[d] and max(M,N)<=L+H
            assert pairs.index(tuple(sorted((bags[d].index(L),bags[d].index(H)))))==p
            assert (int(L>H),int(M<N))==(c,m)
            if q==u==0:
                dups[d,j,r,vals]+=1
                feasible=range(max(0,M-L),min(M,H)+1)
                possible={n>0 for n in (feasible if r else feasible[:1])}
                counts[d,p,'must' if possible=={True} else 'can' if len(possible)==2 else 'never']+=1
    assert len(dups)==2*6*2*24 and set(dups.values())=={1}
    return data,dict(outcome=[[d,p,t,z] for (d,p,t),z in sorted(counts.items())])
def inspect():
    data,stats=validate()
    out={'counts':stats}
    reuse=read(prior/'cases.json')
    for k in MODELS:
        tk=Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
        bag=defaultdict(Counter);nodes=[];naive=0
        for d,p in [(0,4)]+blocks:
            for j,r in product(range(6),range(2)):
                prev,ix=origin(d,p,j,r)
                rows=(reuse if prev else data)['%03d'%ix]
                z,keys=trace(tk,rows)
                if not prev:
                    assert ix==len(nodes)
                    nodes.append(z['nodes']);naive+=z['naive']
                for h,g in enumerate(keys):
                    bag[d,j,h%18][g]+=1
        assert len(bag)==2*6*18 and all(sum(t.values())==48 for t in bag.values())
        unequal=[list(i) for i,t in bag.items() if len(t)!=1]
        out[k]=dict(nodes=nodes,naive=naive,maxnodes=max(nodes),unequal=unequal)
        print(k,len(nodes),sum(nodes),max(nodes),len(unequal),flush=True)
    return out
if __name__=='__main__':cli(inspect)
