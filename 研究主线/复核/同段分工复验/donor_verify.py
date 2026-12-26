"""Check the blind within-paper substitutions. No key used until all branches match."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict, Counter
from itertools import permutations
import csv, json, math, sys
import donor_job as task
from cue_verify import parse, digest

D=task.D
NAMES=['word','local','static','original','short','long','borrow','mean','otherTie','selfAllowed']
avg=lambda xs:sum(xs,F(0))/len(xs)

def load(trial):
    folder=D/(task.name+'程序'+trial)
    files=[folder/f for f in ('run.json','output/receipt.json','cue.py','output/cues.json')]
    a,b=map(parse,files[:2])
    locked=parse(task.pin)['hash']
    assert locked==task.verify()
    assert locked['文字并列复核.json']=='4e2ed201501b7073f2122641659d23c85d1f9bfdfc00e3eeb8456875a0c5a7d4'
    assert locked['cues.json']=='889cfb4e49d72a043ed44480e8527c4601645cddaa72b3991077952b271e7087'
    assert all(locked[x]==v for x,v in a['files'].items())
    assert (a['provider'],a['endpoint'],a['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    for r in (a,b):
        assert not (r['exit'] or r['extra'] or r.get('aborted') or r.get('issue'))
        assert r['inputs']=={x:digest(y)for x,y in task.inputs().items()}
    assert b['unchanged'] and b['source']==digest(files[2]) and a['outputs']=={'cue.py':b['source']}
    assert b['run']==digest(files[0]) and b['output']==digest(files[3]) and b['launcher']==locked['cue_job.py']
    hashes={str(p.relative_to(D).as_posix()):digest(p) for p in files+[Path(__file__),task.pin]}
    return parse(files[-1]),hashes

def top(pool,vector):
    return sorted(t for t in pool if all(vector[t]>=vector[o]-1e-8 for o in pool))

def validate(tree):
    pack=parse(task.inputs()['pack.json'])
    scores=parse(task.inputs()['scores.json'])
    old=parse(D/'文字并列程序1/output/cues.json')
    assert len(scores)==len(old)==len(tree)==637
    text=[r[5][3][5] for r in scores]
    layer=[r[5][3][4] for r in scores]
    groups=defaultdict(list)
    for i,(doc,p,m,b,L,rs)in enumerate(scores):
        groups[doc].append(i)
        assert rs[3][0]==min(L,b+16)
        assert len(text[i])==len(layer[i])==len(pack[doc]['f'])
        assert all(map(math.isfinite,text[i]+layer[i]))
    assert len(groups)==33
    checks=0
    flags={}
    risks={477,478}
    for i,branches in enumerate(tree):
        doc=scores[i][0]
        lens=[len(s)for s in pack[doc]['f']]
        first=top(range(len(lens)),text[i])
        assert first==[v[0]for v in old[i]]
        assert [b[0]for b in branches]==[a for a,A,pairs in old[i]if len(A)>1]
        if not branches:continue
        assert len(branches)==len(first)
        for (a,A,short,long,borrows,ma,mc),(prev,base,pairs)in zip(branches,old[i],strict=True):
            assert a==prev and A==base==top(set(range(len(lens)))-{a},text[i])
            tag='zero' if max(text[i][t]for t in A)==0 else 'positive'
            assert flags.setdefault(i,tag)==tag
            assert short==[t for t in A if all(lens[t]<=lens[x]for x in A)]
            assert long==[t for t in A if all(lens[t]>=lens[x]for x in A)]
            assert [j for j,vs in borrows]==groups[doc]
            for j,vs in borrows:
                assert type(j)is int and all(type(v)is int for v in vs)
                assert vs==top(A,layer[j])
                if i==j:assert vs==pairs[-1][0]
                checks+=1
            for exclude,m in [({i},ma),({i}|risks,mc)]:
                peers=[j for j in groups[doc] if j not in exclude]
                if not peers:
                    assert not m
                    continue
                # Independent sum as exact rationals of binary scores. First round the sum, then average.
                v={c:float(sum((F(layer[j][c])for j in peers),F(0)))/len(peers) for c in A}
                assert m==top(A,v)
            assert all(type(t)is int for t in [a,*A,*short,*long,*ma,*mc])
    assert Counter(flags.values())=={'zero':25,'positive':68}
    return scores,flags,checks

def counts(vs,first,gold):
    assert vs and first not in vs
    return F(1)if first==gold else F(int(gold in vs),len(vs))

def measures(i,branches,peers,weights,prior,y,safe):
    firsts=[]
    donors=defaultdict(list)
    for a,A,short,long,borrow,ma,mc in branches:
        other={j:counts(x,a,y) for j,x in borrow if j in weights}
        assert i in other and all(j in other for j in peers)
        assert len(other)>1
        firsts.append([counts(x,a,y)for x in (A,short,long,mc if safe else ma)]+
                     [avg([v for j,v in other.items() if j!=i])])
        for j in peers:donors[j].append(other[j])
    word,short,long,mean,borrow=map(avg,zip(*firsts,strict=True))
    matrix={j:avg(v) for j,v in donors.items()}
    assert word==F(prior[0]) and matrix[i]==F(prior[9])
    own=matrix[i]
    local,static=F(prior[1]),F(prior[7])
    full=avg(list(matrix.values()))
    cross=avg([matrix[j]for j in peers if j!=i])if len(peers)>1 else None
    return dict(values=dict(zip(NAMES,[word,local,static,own,short,long,borrow,mean,cross,full],strict=True)),
                matrix=matrix)

def permutation(groups,cells):
    dist=Counter({F(0):1})
    den=1
    fixed=F(0)
    for doc,ids in groups.items():
        if len(ids)==1:
            i=ids[0]
            fixed+=cells[i]['matrix'][i]
        assert len(ids)<=8
        local=Counter(sum((cells[i]['matrix'][j]for i,j in zip(ids,p,strict=True)),F(0))
                      for p in permutations(ids))
        den*=math.factorial(len(ids))
        nxt=Counter()
        for a,v in dist.items():
            for b,w in local.items():
                nxt[a+b]+=v*w
        dist=nxt
    assert sum(dist.values())==den
    observed=sum(c['values']['original'] for c in cells.values())
    expected=sum(c['values']['selfAllowed'] for c in cells.values())
    assert observed in dist and sum(k*v for k,v in dist.items())==den*expected
    return dict(den=den,observed=observed,expected=expected,fixed=fixed,lo=min(dist),hi=max(dist),
                ge=sum(v for k,v in dist.items()if k>=observed),eq=dist[observed],
                counts={str(k):dist[k]for k in sorted(dist)})

def evaluate(tree,flags,prior,refs,gate,safe):
    included={i for i,r in enumerate(refs) if not safe or r['risk']=='0'}
    totals=Counter(refs[i]['doc']for i in included)
    groups=defaultdict(list)
    for i,g in flags.items():
        if g==gate and i in included:groups[refs[i]['doc']].append(i)
    cells={i:measures(i,tree[i],peers,included,prior[i]['cover'],int(refs[i]['col']),safe)
           for peers in groups.values()for i in peers}
    assert len(totals)==33
    sub={i:v for i,v in cells.items() if v['values']['otherTie'] is not None}
    def summ(rows):
        scores={}
        for name in NAMES:
            vs={i:v['values'][name] for i,v in rows.items()}
            if None in vs.values():continue
            micro=sum(vs.values(),F(0))
            macro=sum(x/totals[refs[i]['doc']] for i,x in vs.items())/len(totals)
            scores[name]=[micro,macro]
        return scores
    result=summ(cells)
    matched=summ(sub)
    passed=all(result['original'][k]>result[alt][k] for k in (0,1)
               for alt in ('short','long','borrow','mean'))and all(matched['original'][k]>matched['otherTie'][k] for k in (0,1))
    print(gate,'safe' if safe else 'full',len(cells),'within',len(sub),'passes',passed)
    for k,(v,r)in result.items():
        print(k,round(float(v),6),round(float(r*100),6))
    print('matched',[(key,*(round(float(v),7)for v in matched[key])) for key in ('original','otherTie','selfAllowed')])
    perm=None
    if gate=='zero':
        perm=permutation(groups,cells)
        print('permutation', {k:str(v)for k,v in perm.items() if k!='counts'})
    return dict(n=len(cells),m=len(sub),groups=groups,cells=cells,scores=result,paired=matched,passed=passed,permutation=perm)

def main(trial,create):
    tree,hashes=load(trial)
    base,flags,checks=validate(tree)
    with (D/'三套段号.tsv').open(encoding='utf8')as f:
        refs=list(csv.DictReader(f,delimiter='\t'))
    prior=parse(D/'文字并列复核.json')['rows']
    assert [r['global']for r in refs if r['risk']!='0']==['477','478']
    for i,(s,r,a) in enumerate(zip(base,refs,prior,strict=True)):
        assert i==int(r['global'])==a['i'] and s[0]==r['doc']==a['doc']
        assert s[1:3]==[int(r['p']),int(r['m'])]
        assert set(a['gates'])=={flags.get(i,'off')}
    out={g:{tag:evaluate(tree,flags,prior,refs,g,tag=='clear') for tag in ('all','clear')}for g in ('zero','positive')}
    passed=all(sub['passed']for sub in out['zero'].values())
    report=dict(hashes=hashes,checks=checks,passed=passed,results=out)
    expected=(json.dumps(report,ensure_ascii=False,allow_nan=False,default=str,separators=(',',':'))+'\n').encode()
    path=D/'同篇换位复核.json'
    if create:
        with path.open('xb')as f:f.write(expected)
    assert path.read_bytes()==expected
    print('OK',checks,passed,digest(path))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1]in ('make','check')and sys.argv[2]in ('1','2')
    main(sys.argv[2],sys.argv[1]=='make')

