"""Verify literal coverage on each final instruction and the same four native tokenizers."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'动作与名称'
sys.path.insert(0,str(OLD))
from check_inputs_action import cases, read, action, HEAD, MODELS, path, Tokenizer, folder, cli, verify, sha, np, base
DATA=ROOT/'cases.json'
NAMES='KRIV'
MODES=['follows that decision, not its opposite','follows its opposite, not that decision',
       'overrides that decision and uses the initial classification',
       'overrides that decision and uses the revised classification']
B=range(2)

def apply(line,prev):
    assert line.startswith('The final record ')
    if 'overrides' in line:
        who=line.split(' uses the ')[1].split()[0]
        return ['initial','revised'].index(who)
    return prev^int(line.split(' follows ')[1].split(',')[0]=='its opposite')

def validate():
    verify(ROOT/'登记.json')
    verify(ROOT/'输入封存.json')
    assert sha(DATA)==sha(ROOT/'输入/cases.json')
    old,_=cases()
    groups={}
    for rows in old.values():
        groups.setdefault(rows[0][0],[]).append([r for r in rows if r[2][2]=='0'])
    selected=[g[k] for g in groups.values() for k in (0,-1)]
    data=read(DATA)
    assert list(data)==[f'{i:03d}' for i in range(48)]
    outcomes=Counter()
    for j,batch in enumerate(data.values()):
        x=j%4
        for row,r,ix in zip(batch,selected[j//4],product(B,B,B,B,range(4)),strict=True):
            m,p,tag,name,t,l,h=row
            o,i,n,a,u=ix
            assert [m,p,tag]==r[:3] and list(map(int,tag))==[o,i,0,n,a,u] and name==NAMES[x]
            raw=t.splitlines()
            assert t=='\n'.join(raw) and raw[p+3]=='The final record '+MODES[x]+'.'
            assert raw[-1].startswith('The final category is')
            part=raw[:p+3]+raw[p+4:]
            part[-1]=part[-1].replace('The final category','The recorded category')
            assert '\n'.join(part)==r[4]
            offset=len(raw[p+3])+1+(-3 if u else 0)
            assert (l,h)==(r[5]+offset,r[6]+offset)
            assert t[l:h]==r[4][r[5]:r[6]]
            chosen,s,z=action(raw[p+2])
            assert (n,a)==(s,z)
            if not u:
                final=apply(raw[p+3],chosen)
                correct=HEAD.index(raw[p+(o^final)].split(': ')[1][:-1])
                assert correct==i^([n^a,n^a^1,0,1][x])
                outcomes['literal']+=1
                outcomes['unchanged_'+name]+=int(correct==i^n^a)
                outcomes['says_decision_'+name]+=int(x<2)
    assert len(selected)==12 and outcomes['literal']==768
    return data,dict(outcomes)

def trace(tk,rows):
    edges={}
    obs=[];ids=[];refs=[];paths=[];bags={}
    for row in rows:
        seq,l,h=path(tk,row)
        u=int(row[2][-1])
        if u>=2:
            assert seq[:l]==paths[1-u] and h-l==2
        if u==1:
            assert seq[:len(paths[-1])]==paths[-1]
        key=[sorted(seq),l,h,seq[l:h]]
        assert bags.setdefault(u,key)==key
        paths.append(seq)
        node=-1
        for j,w in enumerate(seq):
            node=edges.setdefault((node,w),len(edges))
            if j>=l:obs.append(node)
        refs.append([l,h,len(ids),len(ids)+h-l]);ids.extend(seq[l:h])
    assert len(edges)<=3300
    return dict(nodes=len(edges),obs=obs,refs=refs,ids=ids,naive=sum(map(len,paths))),bags

def check():
    data,parsed=validate()
    out={'literal':parsed}
    for k in MODELS:
        t=Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
        stats=[]
        for g,r in data.items():
            row,b=trace(t,r)
            if int(g)%2==0:previous=b
            stats.append([g,row['nodes'],row['naive'],b==previous])
        out[k]=stats
        print(k,max(e[1] for e in stats),sum(e[1] for e in stats),sum(1 for e in stats if not e[3]))
    print(parsed)
    return out
if __name__=='__main__':cli(check)
