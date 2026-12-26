"""Reconstruct each source address, changed digit and native path without using make.py."""
from pathlib import Path
from itertools import product
from collections import Counter
import re,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'同组子项'))
from verify_passes import MODELS,Tokenizer,folder,read,sha,cli,verify,base,np
DATA=ROOT/'cases.json'
SITES=[(8,547),(9,448),(10,90),(13,780),(18,490),(18,630),(19,235),(19,630),(19,691)]
def validate():
    for label in ['登记','输入封存','造输入前','首次核对封存']:verify(ROOT/(label+'.json'))
    assert sha(DATA)==sha(ROOT/'输入/cases.json')
    doc=read(ROOT.parent/'断点两边/passage.json')
    keys=read(ROOT/'问法.json')
    assert sorted((int(k),m.start()) for k,v in doc.items() if int(k)>=8 for m in re.finditer(r'\b0\.08\b',v))==SITES
    packed=read(DATA)
    assert list(packed)==[('%03d'%i) for i in range(38)]
    for g,rows in packed.items():
        j,t=divmod(int(g),19)
        assert len(rows)==81
        tail=(19,24)[j]
        orig=[doc[str(k)] for k in range(8,tail+1)]
        src=rows[0][4]
        para=src.split('\n\n')
        assert list(map(len,orig))==list(map(len,para))
        edits=[(i+8,u,b) for i,(a,v) in enumerate(zip(orig,para,strict=True))
                for u,(x,b) in enumerate(zip(a,v,strict=True)) if x!=b]
        if t:
            k,p=SITES[(t-1)//2]
            assert edits==[(k,p+3,'7' if t%2 else '9')]
        else: assert not edits
        for i,(k,p) in enumerate(SITES):
            off=sum(len(x)+2 for x in orig[:k-8])+p
            assert rows[i]==['site',i,str(t),str(j),src,off,off+4]
        for row,(w,q,u) in zip(rows[9:],product(range(2),range(9),range(4)),strict=True):
            a,b,c,d,s,l,h=row
            assert (a,b,c,d)==('ask',q,str(w)+str(u),str(j))
            assert s.startswith(src) and h==len(s) and s[l:h]==[':','0.07','0.08','0.09'][u]
            assert s[len(src):].split('\n')==['','','Transcribe the number at the specified place literally, even if inconsistent elsewhere.',
                                            'Question: '+keys[q][w],'Answer:'+['',' 0.07',' 0.08',' 0.09'][u]]
    return packed,{'sites':[list(x) for x in SITES],'batches':len(packed),'readouts':sum(map(len,packed.values()))}
def trace(tk,rows):
    edges={};ids=[];obs=[];refs=[];cache={}
    naive=0;maxlen=0
    for ix,row in enumerate(rows):
        s,l,h=row[-3:]
        if s not in cache:
            enc=tk.encode(s,add_special_tokens=False)
            p=enc.ids
            assert tk.decode(p,skip_special_tokens=False)==s
            cache[s]=p,enc.offsets
        p,offsets=cache[s]
        a=next(i for i,(lo,hi) in enumerate(offsets) if hi>l)
        b=max(i for i,(lo,hi) in enumerate(offsets) if lo<h)+1
        assert s[offsets[a][0]:l] in ('',' ') and offsets[b-1][1]==h
        if ix>=9:
            u=int(row[2][-1])
            bare=cache[rows[0][4]][0]
            assert b==len(p) and p[:len(bare)-1]==bare[:-1]
            # BLOOM merges the paragraph-final period with both newlines.
            if p[len(bare)-1]!=bare[-1]:
                assert tk.decode(bare[-1:],skip_special_tokens=False)=='.'
                assert tk.decode(p[len(bare)-1:len(bare)],skip_special_tokens=False)=='.\n\n'
            assert refs[8][1]<len(bare)-1
            if u:
                prompt=cache[rows[ix-u][4]][0]
                assert p[:len(prompt)]==prompt and a-len(prompt) in (0,1)
                if u==1:pre=p[:a]
                else:assert p[:a]==pre
            else:assert b==a+1
        k=-1;naive+=b;maxlen=max(maxlen,b)
        for i in range(b):
            k=edges.setdefault((k,p[i]),len(edges))
            if i>=a:obs.append(k)
        refs.append([a,b,len(ids),len(ids)+b-a])
        ids.extend(p[a:b])
    assert len(edges)<=3300 and maxlen<=3450
    return dict(nodes=len(edges),naive=naive,ids=ids,obs=obs,refs=refs,maxlen=maxlen),cache[rows[0][4]][0]
def inspect():
    batches,details=validate()
    result={'counts':details}
    for k in MODELS:
        tk=Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
        stats=[];diffs=[]
        for g,rows in batches.items():
            x,full=trace(tk,rows)
            stats.append(x)
            t=int(g)%19
            if not t:
                base_ids=full; original=x['refs']; bags={}
            else:
                assert x['refs']==original
                different=[p for p,(a,b) in enumerate(zip(base_ids,full,strict=True)) if a!=b]
                a,b,*_=original[(t-1)//2]
                assert different and all(a<=q<b for q in different)
                assert bags.setdefault(t%2,Counter(full))==Counter(full)
                diffs.append(different)
        result[k]=dict(nodes=[x['nodes'] for x in stats],naive=sum(x['naive'] for x in stats),
                       maxlen=max(x['maxlen'] for x in stats),diffs=diffs,sites=stats[0]['refs'][:9])
        print(k,result[k]['maxlen'],sum(result[k]['nodes']),max(result[k]['nodes']),sorted(set(map(len,diffs))),flush=True)
    return result
if __name__=='__main__':cli(inspect)
