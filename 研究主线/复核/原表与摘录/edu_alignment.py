"""Align six already located triples. No model inference and no reader answers."""
import sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_math import *
from itertools import permutations,product
from math import lcm
from functools import lru_cache

REGIONS=('questions','methods','results','discussion','conclusions','files')
ID=tuple(range(3))
P=list(permutations(ID))
EDGES=tuple(combinations(range(6),2))
CHAIN=tuple((a,b)for a,b in EDGES if b==a+1)
GOLD=(0,1,1,0,1,1)  # Indices in P. From input roles to their surface slots, not a feature.

def packets():
    pub=article('d05')
    s=load('题号与操作.json')
    assert s['mismatch_count']==0 and len(s['verified'])==112
    z=[[pub[f'P{j}']for j in r] for r in (range(30,33),range(77,80))]
    z+=s['main_headings']
    parts=re.split('(?=Firstly,|Secondly,|Thirdly,)',pub['P109'])
    assert len(parts)==4 and not parts[0]
    z.extend([parts[1:],[v['heading']for v in s['sources']]])
    assert len(z)==6 and all(len(v)==3 for v in z)
    return [[re.sub(r'\s+',' ',re.sub(r'(?i)\(\s*RQ\s*\d+\s*\)|\d+','',s)).strip()for s in row]for row in z]

def words(s):return re.findall(r'[a-z]{2,}',s.lower())
def reprs(z,kind,drop=None):
    def rep(i,s):
        if kind=='length':
            if drop and i==drop[0]:
                s=re.sub(r'\s+',' ',re.sub(r'(?i)(?<![a-z])'+drop[1]+'(?![a-z])','',s)).strip()
            return len(s)
        w=set(k for k in words(s) if drop!=(i,k))
        return w if kind=='word' else {k[m:m+3]for k in w for m in range(len(k)-2)}
    return [[rep(i,s)for s in row]for i,row in enumerate(z)]

def sim(x,y):
    if isinstance(x,int):return F(-abs(x-y))
    return F(len(x&y),len(x|y)) if x|y else F(0)

def perm(a,b): # element at position t in a is paired with what position in b
    return tuple(P[b][P[a].index(t)] for t in ID)
REL=tuple(tuple(P.index(perm(a,b))for b in range(6)) for a in range(6))
def matrix(u,v):return [[sim(x,y) for y in v]for x in u]
def costs(m):return tuple(sum(m[i][j]for i,j in enumerate(p))for p in P)
def inspect(data):
    acc=[]
    for i,j in EDGES:
        m=matrix(data[i],data[j])
        vals=costs(m)
        opt=[k for k,v in enumerate(vals) if v==max(vals)]
        answer=REL[GOLD[i]][GOLD[j]]
        top=[[t for t,v in enumerate(row)if v==max(row)]for row in m]
        acc.append(dict(pair=(i,j),expected=answer,ordered_match=sum(a==b for a,b in enumerate(P[answer])),
                        opt=opt,truth_unique=opt==[answer],truth_possible=answer in opt,
                        independent=top,independent_correct=sum([k]==o for k,o in zip(P[answer],top)),
                        independent_possible=sum(k in o for k,o in zip(P[answer],top)),
                        scores=list(map(str,vals))))
    return acc

def edge_values(data):
    return {(i,j):costs(matrix(data[i],data[j])) for i,j in EDGES}

def assignments():
    yield from ((0,)+a for a in product(range(6),repeat=5))

def best(values,edges,detail=False):
    denom=lcm(*(x.denominator for e in edges for x in values[e]))
    scored={}
    for e in edges:
        v=values[e]
        scored[e]=[int((max(v)-x)*denom) for x in v]
    def exact(assignment):
        return sum(scored[i,j][REL[assignment[i]][assignment[j]]]for i,j in edges)
    orig=exact(GOLD)
    if detail:
        ranking=sorted((exact(x),x)for x in assignments())
        win=[x for cost,x in ranking if cost==ranking[0][0]]
        return dict(total=len(ranking),unique=win==[GOLD],possible=GOLD in win,
                    winner_count=len(win),examples=win[:5],sum_loss=str(F(ranking[0][0],denom)),
                    gold_loss=str(F(orig,denom)),nearest_other_minus_gold=str(F(min(v for v,a in ranking if a!=GOLD)-orig,denom)))
    # Exact upper-bound pruning: partial loss cannot decrease.
    order=[[(i,scored[i,j]) for i in range(j) if (i,j)in scored]for j in range(6)]
    def visit(seq,cost):
        if len(seq)==6:return 0 if seq==GOLD else (1 if cost==orig else 2)
        tie=0
        for a in range(6):
            loss=cost
            for i,r in order[len(seq)]:
                loss+=r[REL[seq[i]][a]]
                if loss>orig:break
            if loss<=orig:
                tie=max(tie,visit(seq+(a,),loss))
                if tie==2:return 2
        return tie
    return ['unique','tie','lost'][visit((0,),0)]

def run():
    z=packets()
    checks={}
    for kind in ('length','word','trigram'):
        data=reprs(z,kind)
        by_edge=inspect(data)
        values=edge_values(data)
        full=best(values,EDGES,True)
        chain=best(values,CHAIN,True)
        assert (best(values,EDGES)=='unique')==full['unique']
        assert (best(values,CHAIN)=='unique')==chain['unique']
        summary={v:sum(t[v] for t in by_edge)for v in ['ordered_match','truth_unique','truth_possible','independent_correct','independent_possible']}
        print(kind,summary,'full',full,'chain',chain)
        changes=[]
        for i,row in enumerate(z):
            for word in sorted(set(words(' '.join(row)))):
                altered=reprs(z,kind,(i,word))
                v=values.copy()
                for a,b in EDGES:
                    if i in (a,b):
                        v[a,b]=costs(matrix(altered[a],altered[b]))
                changes.append([i,word,best(v,EDGES),best(v,CHAIN)])
        print(len(changes),'all unstable',sum(a[2]!='unique'for a in changes),'chain unstable',sum(a[3]!='unique'for a in changes))
        if full['unique']:print('full failures',[a for a in changes if a[2]!='unique'][:20])
        checks[kind]=dict(summary=summary,complete=full,adjacent=chain,pairs=by_edge,drops=changes)
    return dict(before=sha((ROOT/'编号错接复查前.md').read_bytes()),source=sha((ROOT/'题号与操作.json').read_bytes()),
                indices_from=0,regions=REGIONS,common_to_local=P,reference=GOLD,inputs=z,results=checks)
if __name__=='__main__':execute('问题对齐.json',run)
