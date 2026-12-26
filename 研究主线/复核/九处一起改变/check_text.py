"""Validate all 48 mixed variants by the geometry of their sets of HIGH addresses."""
import sys,importlib.util,re
from pathlib import Path
from itertools import combinations,product
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'cases.json'
prior=ROOT.parent/'同一个数的不同用途'
spec=importlib.util.spec_from_file_location('prevlong',prior/'check_text.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
from verify_passes import MODELS,Tokenizer,folder,read,sha,cli,verify,base,np
trace=old.trace
# Grid entries are original positions, inverted by hand from the two registrations.
GRIDS=[[[0,1,2],[3,4,5],[6,7,8]],[[1,3,8],[5,0,7],[2,6,4]]]

def classes(grid):
    rows=list(grid)
    cols=list(zip(*grid))
    diag=[[grid[i][(r-i)%3] for i in range(3)] for r in range(3)]
    other=[[grid[i][(i-r)%3] for i in range(3)] for r in range(3)]
    groups=list(map(set,rows+cols+diag+other))
    assert Counter(v for g in groups for v in combinations(sorted(g),2))==Counter(combinations(range(9),2))
    return groups

def validate():
    for tag in ('造输入前','输入封存','登记'):verify(ROOT/(tag+'.json'))
    for tag in ('执行封存','输入封存'):verify(prior/(tag+'.json'))
    assert sha(DATA)==sha(ROOT/'输入/cases.json')
    orig=read(ROOT/'base.json')
    assert orig==read(prior/'cases.json')['019']
    doc=orig[0][4]
    assert doc=='\n\n'.join(read(ROOT.parent/'断点两边/passage.json')[str(i)] for i in range(8,25))
    spots=[m.start() for m in re.finditer(r'\b0\.08\b',doc)]
    assert len(spots)==9
    data=read(DATA)
    assert list(data)==['%03d'%n for n in range(48)]
    seen=defaultdict(list);sets=[]
    for name,rows in data.items():
        h,z=divmod(int(name),12);e,b=divmod(h,2)
        s=rows[0][4]
        assert len(s)==len(doc)
        actual=[i for i,(u,v) in enumerate(zip(doc,s)) if u!=v]
        assert actual==[x+3 for x in spots]
        assert {s[v] for v in actual}==set('79')
        hi={i for i,k in enumerate(actual) if s[k]=='9'}
        wanted=classes(GRIDS[e])[z]
        assert (set(range(9))-hi if b else hi)==wanted
        seen[s].append(name)
        sets.append(sorted(hi))
        for n,(x,y) in enumerate(zip(rows,orig,strict=True)):
            expected=y.copy()
            assert y[4].startswith(doc)
            expected[4]=s+y[4][len(doc):]
            if n<9:
                expected[2]=name
                assert y[-2:]==[spots[n],spots[n]+4]
            assert x==expected
    return data,dict(high=sets,repeats=[z for z in seen.values() if len(z)>1],distinct=len(seen))

def inspect():
    data,record=validate()
    res={'counts':record}
    for k in MODELS:
        tk=Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
        ref,seq=trace(tk,read(ROOT/'base.json'))
        want=read(prior/'输入核对.json')[k]
        assert ref['nodes']==want['nodes'][19]
        groups=defaultdict(set);nodes=[];naive=0
        for i,rows in enumerate(data.values()):
            obs,words=trace(tk,rows)
            assert obs['refs']==ref['refs'] and len(words)==len(seq)
            modified=[n for n,(a,b) in enumerate(zip(seq,words)) if a!=b]
            assert [[u] for u in modified]==want['diffs'][18::2]
            assert obs['nodes']==ref['nodes']
            groups[(i//12)%2].add(tuple(sorted(Counter(words).items())))
            nodes.append(obs['nodes']);naive+=obs['naive']
        assert all(len(b)==1 for b in groups.values())
        res[k]=dict(nodes=nodes,maxlen=ref['maxlen'],naive=naive,unequal=[])
        print(k,nodes[0],len(nodes),sum(nodes),record['distinct'],record['repeats'])
    return res
if __name__=='__main__':cli(inspect)
