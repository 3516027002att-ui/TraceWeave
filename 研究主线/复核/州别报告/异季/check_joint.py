"""Read named states and tied leaders jointly. All counts are conditional on specified rules."""
import json,hashlib,re,argparse
from pathlib import Path
from itertools import product, combinations
from collections import Counter, defaultdict
from fractions import Fraction as F
HERE=Path(__file__).resolve().parent
def read(p):return json.loads((HERE/p).read_bytes())
def verify(p):
    for name,s in read(p)['files'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==s
def names_in(x,names):
    # Longer names (West Virginia) must match first.
    p=r'\b(?:'+('|'.join(sorted(names,key=len,reverse=True)))+r')\b'
    return re.findall(p,x)
def peak(v,sg):
    t=[a*sg for a in v['points']]
    return tuple(j for j,a in enumerate(t) if a==max(t) and a>0)
def eligible(v,criterion,sg):
    if criterion=='all':return True
    if criterion=='rule':return sg<0 or v['percent']>0
    return (v['sign'] if criterion.startswith('level') else v['percent'])*(1 if criterion.endswith('+') else -1)>0
def strict_count(f,j,sg,criterion,tie):
    return [n for n,v in f['states'].items() if eligible(v,criterion,sg) and j in (a:=peak(v,sg)) and (tie or len(a)==1)]
def counts(f,sg,rows,crit):
    # Aggregate counts over simultaneous choices, for a unique positive/negative
    # maximum whenever one is present. A state with no contributor in that
    # direction makes no assignment. Named inclusions constrain the same choice.
    pairs=[(u['idx'],u['n']) for u in rows]
    columns=[k for k,_ in pairs]
    assert len(set(columns))==len(columns)
    target=tuple(n for _,n in pairs)
    fixed=Counter();ties={};absent=[];ignored=[]
    for n,v in f['states'].items():
        if not eligible(v,crit,sg):ignored.append(n);continue
        options=peak(v,sg)
        if len(options)==1:fixed[options[0]]+=1
        elif len(options)>1:ties[n]=options
        else:absent.append(n)
    named={}
    for i,row in enumerate(rows):
        for name in row['named']:named.setdefault(name,[]).append(i)
    reach=Counter()
    for chosen in product(*ties.values()):
        used=dict(zip(ties,chosen))
        winners={n:used.get(n,peak(v,sg)[0] if peak(v,sg) else None)
                 for n,v in f['states'].items() if eligible(v,crit,sg)}
        if any(winners.get(n)!=columns[j] for n,ids in named.items() for j in ids):continue
        support=fixed+Counter(chosen)
        reach[tuple(support[j] for j in columns)]+=1
    impossible=[]
    for k in range(1,len(columns)+1):
        for t in combinations(range(len(columns)),k):
            if any(set(m).issubset(t) for m in impossible):continue
            if not any(all(v[i]==target[i] for i in t) for v in reach):impossible.append(list(t))
    return dict(target=list(target),leaders=columns,unassigned=absent,ignored=ignored,
                ties={k:list(v) for k,v in ties.items()},common=reach[target],
                support=[[list(v),count] for v,count in sorted(reach.items())],
                impossible_given_names=impossible)
def windows(f,state):
    v=f['states'][state]
    # In units of 0.01 percentage point. Show actual completions preserving
    # printed levels (million), annualized rate and sum of contributions.
    rate=10000*((F(v['current'],v['previous']))**4-1)
    assert abs(rate-100*F(str(v['percent'])))<5
    diff=(rate-sum(v['points']))/len(v['points'])
    t=peak(v,1);assert len(t)==2
    ans=[]
    for sign in (-1,0,1):
        a=[F(x)+diff for x in v['points']]
        a[t[0]]+=F(sign,10);a[t[1]]-=F(sign,10)
        assert sum(a)==rate and all(abs(x-y)<F(1,2) for x,y in zip(a,v['points']))
        win=[j for j,w in enumerate(a) if w==max(a)]
        assert win==([t[0]] if sign==1 else [t[1]] if sign==-1 else list(t))
        ans.append(dict(winners=win,changed=[float(a[j]/100) for j in t]))
    return dict(sum_rate=float(rate/100),shift_each=str(diff/100),cases=ans)
def verify_joint():
    verify('早季读前封存.json')
    all_=read('核对.json')
    assert not all_['quote_warnings'] and not all_['second_errors']
    plain={r['quarter']:r['body'] for r in read('首读/index.json')}
    plain['2024Q3']=[r['s'] for r in read('../article.json')[1:]]
    rows=[];by=defaultdict(list)
    for c in sorted(all_['claims'],key=lambda v:v['q']):
        if not 'conditions' in c:continue
        q=c['q'];sg=1 if c['kind']=='plus' else -1
        f=all_['frames'][q]
        j=[h[:4] for h in f['head']].index(c['tag'])
        sentence=plain[q][c['line']-1]
        tail=sentence.split(c['phrase'])[1].split('.')[0]
        inc=names_in(tail,f['states'])
        assert ('including' in tail)==bool(inc)
        results={k:[len(strict_count(f,j,sg,k,t)) for t in (False,True)]
                 for k in ('all','level+','shown+','level-','shown-','rule')}
        selected=strict_count(f,j,sg,'rule',False)
        x=dict(q=q,idx=j,label=c['tag'],kind=c['kind'],n=c['target'],address=c['line'],
               phrase=c['phrase'],named=inc,members=selected,results=results,
               missing=[n for n in inc if n not in selected])
        rows.append(x)
        by[q,sg].append(x)
    joint={};proof={}
    for (q,sg),r in by.items():
        frame=all_['frames'][q];name=q+('+' if sg>0 else '-')
        joint[name]=counts(frame,sg,r,'rule')
        for n in joint[name]['ties']:
            if sg>0:proof[f'{q} {n}']=windows(frame,n)
    heads={}
    for q,f in sorted(all_['frames'].items()):
        direction=-1 if 'decreased in' in plain[q][0].split(',')[0] else 1
        assert len(f['headline'])==1
        heads[q]=[direction,f['headline'][0],sum(v['sign']==direction for v in f['states'].values()),
                  sum(v['percent']*direction>0 for v in f['states'].values())]
    return dict(rows=rows,joint=joint,examples=proof,headlines=heads)

if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=verify_joint()
    for cat in ['plus','offset','minus']:
        part=[r for r in out['rows'] if r['kind']==cat]
        print(cat,len(part),sum(len(r['named']) for r in part),[r['missing'] for r in part if r['missing']])
        print({c:[sum(v['results'][c][i]==v['n'] for v in part) for i in (0,1)] for c in part[0]['results']})
    print(out['headlines'])
    print([(k,v['common'],v['impossible_given_names']) for k,v in out['joint'].items()])
    print(out['joint']['2023Q4+']['support'])
    print(out['examples']['2023Q4 Arizona'])
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1,allow_nan=False)
    if a.check:assert read(a.check)==out
