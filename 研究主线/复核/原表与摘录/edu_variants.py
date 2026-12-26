"""Check alignment under restricted wording and region choices. No new models."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_alignment import *
from itertools import combinations
from collections import Counter

def proposals():
    z=packets()
    yield 'as_is',z
    edited=[
        'The impact of flipped classroom teaching on motivation to learn English',
        'Motivation to learn English under flipped classroom instruction',
        'How the flipped classroom affects students’ motivation to learn English',
        'How motivated are students to learn English in the flipped classroom?',
        'Motivation for English learning and the impact of flipped classroom teaching']
    groups=[
        ['Effects on motivation to learn English','Effects on English proficiency','Predicting English proficiency from the four motivation factors'],
        ['How teaching affected motivation to learn English','How teaching affected English test scores','Which motives predicted English test scores?'],
        ['Differences in English learning motivation','Differences in English proficiency','Prediction of English proficiency']]
    for i,t in enumerate(edited,1):yield 'edit'+str(i),z[:2]+[['.. '+t]+z[2][1:]]+z[3:]
    for k,r in zip('abc',groups):yield 'all_'+k,z[:2]+[['.. '+t for t in r]]+z[3:]
    pub=article('d05')
    def clean(q):return re.sub(r'\s+',' ',re.sub(r'(?i)\(\s*RQ\s*\d+\s*\)|\d+','',q)).strip()
    first=[clean(pub[f'P{i}'])for i in [80,83,86]]
    discussion=[clean(pub[f'P{i}'])for i in [89,95,102]]
    tables=[' '.join(clean(pub['T'+str(t)])for t in group)for group in [range(8,12),range(12,16),range(16,18)]]
    together=[' '.join(v) for v in zip(z[2],first,tables)]
    for key,v in [('first',first),('table',tables),('join',together)]:
        yield key,z[:2]+[v]+z[3:]
    for key,v in [('head',z[2]),('first',first),('table',tables),('join',together)]:
        yield key+'_discuss',z[:2]+[v,discussion]+z[4:]

def posthoc(s):
    a=bool(re.search(r'\bmotivat',s,re.I))
    b=bool(re.search(r'\b(?:flipped|pre-test)\b',s,re.I))
    return {(True,True):0,(True,False):1,(False,True):2}.get((a,b),-1)

def trees(edges):
    # A tree can use all its local best permutations. Fail ties and incorrect local optima.
    if len(edges)<5:return []
    out=[]
    for sub in combinations(sorted(edges),5):
        seen={0}
        while True:
            grown=seen.union(*(set(e)for e in sub if seen.intersection(e)))
            if seen==grown:break
            seen=grown
        if len(seen)==6:out.append(sub)
    return out

def run():
    z0=packets()
    ref=load('问题对齐.json')
    assert z0==ref['inputs']
    data={}
    good={}
    assert len(trees(EDGES))==1296
    for key,z in proposals():
        row={'results':z[2],'discussion':z[3]}
        hits=[[int(P[GOLD[i]].index(a)==posthoc(s)) for a,s in enumerate(u)]for i,u in enumerate(z)]
        row['shortcut']=[sum(v) for v in hits]
        row['only_surface']=sum([sum(int(P[GOLD[i]].index(a)==(0 if not a else (1 if re.search(r'\bmotivat',s,re.I)else 2))) for a,s in enumerate(u))for i,u in enumerate(z)])
        if key=='as_is':assert all(sum(v)==3 for v in hits) and row['only_surface']==18
        for kind in ('word','trigram'):
            features=reprs(z,kind)
            trial=inspect(features)
            clean={v['pair']for v in trial if v['truth_unique']}
            good[key,kind]=clean
            vals=edge_values(features)
            all_edges=best(vals,EDGES,True)
            chain=best(vals,CHAIN,True)
            # What is possible with the supplement entirely absent? The free final permutation contributes 6 ties.
            main=best(vals,[e for e in EDGES if e[1]!=5],True)
            row[kind]=dict(pairs=len(clean),complete=all_edges,adjacent=chain,
                           publication_only_unique=main['possible'] and main['winner_count']==6,
                           publication_only_possible=main['possible'],trees=len(trees(clean)),
                           failure_pairs=sorted(set(EDGES)-clean))
        print(key, sum(row['shortcut']),row['only_surface'],[(v['pairs'],v['trees'],v['complete']['unique'],v['complete']['examples'][0],v['adjacent']['unique'],v['publication_only_unique'])for v in [row['word'],row['trigram']]])
        data[key]=row
    # Post hoc envelope. No choosing the best tree on each version.
    families={'orig':['as_is'],'four_raw':['as_is','first','table','join'],'eight_raw':[k for k in data if not k.startswith(('edit','all_'))],'all':list(data)}
    robust={}
    for label,keys in families.items():
        stats={}
        for met in [('word',),('trigram',),('word','trigram')]:
            allowed=set(EDGES).intersection(*(good[k,q] for k in keys for q in met))
            ts=trees(allowed)
            stats['+'.join(met)]=dict(good=sorted(allowed),trees=len(ts),first=ts[:1])
        robust[label]=stats
        print(label,[t['trees'] for t in stats.values()])
    return dict(before=sha((ROOT/'结果标题改写前.md').read_bytes()),base=sha((ROOT/'问题对齐.json').read_bytes()),
                regions=REGIONS,keys=GOLD,permutations=P,trials=data,shared=robust)
if __name__=='__main__':execute('标题与段落对齐.json',run)
