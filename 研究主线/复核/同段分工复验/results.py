"""Post-seal statistics. Separate pair order conditional on candidate identity from free retrieval."""
import json,math,sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import mean
from itertools import chain
H=Path(__file__).resolve().parent
CORE=['b_T','b_Tqwen0','b_Tqwen12']
MOVE='move_b_Tqwen12'
def output(p,v):
    raw=json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    f=H/(p+'.json')
    if f.exists():assert json.loads(raw)==json.loads(f.read_bytes())
    else:
        with f.open('x',encoding='utf8')as h:h.write(raw)
def counts(seq):return dict(Counter(seq))
def avg(a):return float(mean(a))if a else None
def scores(cases):
    ans={}
    for name,group in cases.items():
        if group:ans[name]=F(sum(1+r['verdict']for r in group),len(group)*2)
    return ans
def describe(cases):
    flat=list(chain.from_iterable(cases.values()))
    q=scores(cases)
    return dict(n=len(flat),docs=len(q),left=[k for k in cases if k not in q],macro=avg(q.values()),
        per={k:str(v)for k,v in q.items()},order=[sum(r['verdict']==v for r in flat)for v in [1,0,-1]],
        both=sum(r['both']for r in flat),top3both=sum(r['three']for r in flat),
        macro_both=avg([mean(r['both']for r in rows)for rows in cases.values()if rows]),
        reader_both=sum(r['reader']for r in flat))
def summarize(D,m):
    singles={k:[j for j in d['methods'][m]['ranks']if j>0]for k,d in D.items()}
    ranks=list(chain.from_iterable(singles.values()))
    pairs={k:d['methods'][m]['pairs']for k,d in D.items()}
    blocks={k:d['methods'][m]['blocks']for k,d in D.items()};allblocks=list(chain.from_iterable(blocks.values()))
    result=dict(single=dict(n=len(ranks),top=sum(x==1 for x in ranks),three=sum(x<=3 for x in ranks),
        macro_top=avg([mean(j==1 for j in a)for a in singles.values()if a]),macro_three=avg([mean(j<=3 for j in a)for a in singles.values()if a]),
        cutoff_ties=sum(d['methods'][m]['cutoff_ties']for d in D.values())),
        pairs=describe(pairs),without_t16=describe({k:a for k,a in pairs.items()if k!='t16'}),
        block=dict(n=len(allblocks),count=[sum(q['verdict']==v for q in allblocks)for v in [1,0,-1]],
          macro_win=avg([mean(t['verdict']==1 for t in seq)for seq in blocks.values()if seq]),
          every_first=sum(q['choice']for q in allblocks),
          single_swaps_insufficient=sum(q['pairs_win']and q['verdict']==-1 for q in allblocks)))
    for g in ['same','first','clean']:
        result[g]=describe({k:[t for t in a if t[g]]for k,a in pairs.items()})
    if m in CORE:
        result['trim']={}
        for cap in ('1','3','all'):
            rows=list(chain.from_iterable(pairs.values()))
            lose=[];docstats={}
            for k in D:
                sb=counts(r['trim'][cap]['status']for r in blocks[k])
                pg=counts(r['k'+cap]for r in pairs[k])
                docstats[k]=dict(blocks=sb,pairs=pg)
                for b in blocks[k]:
                    if b['trim'][cap]['status']in ['win','fixed']and b['verdict']<=0:
                        lose.append([k,b['p'],b['trim'][cap]['status'],b['verdict']])
            result['trim'][cap]=dict(pair=counts(q['k'+cap]for q in rows),
                fixed_outcome=counts(str(q['verdict'])for q in rows if q['k'+cap]=='fixed'),
                test_outcome=counts(str(q['verdict'])for q in rows if q['k'+cap]=='test'),
                block=counts(b['trim'][cap]['status']for b in allblocks),
                change=counts(str(q)for b in allblocks for q in b['trim'][cap].get('change',[])),
                apparent=lose,docs=docstats)
        local=[z for b in allblocks for z in b['local']]
        wins=[[[v>1e-8 for v in values]for values in row]for row in local]
        result['local']=dict(n=len(local),flips=sum(len(set(tuple(q)for q in row))>1 for row in wins),
                    by_source=[sum(len(set(q[p]for q in row))>1 for row in wins)for p in (0,1,2)],
                    totals=[[sum(row[j][p]for row in wins)for p in (0,1,2)]for j in (0,1,2)])
    return result
def comparison(D,m,n):
    A=scores({k:d['methods'][m]['pairs']for k,d in D.items()})
    B=scores({k:d['methods'][n]['pairs']for k,d in D.items()})
    assert A.keys()==B.keys() and len(A)>0
    diff={k:A[k]-B[k] for k in A}
    pos=sum(v>0 for v in diff.values());neg=sum(v<0 for v in diff.values())
    count=pos+neg
    raw=min(F(1),F(2*sum(math.comb(count,i)for i in range(min(pos,neg)+1)),2**count))
    return dict(method=m,base=n,delta=avg(diff.values()),sign=[pos,len(diff)-count,neg],
                exact=str(raw),p=float(raw),differences={k:str(v)for k,v in diff.items()})
def holm(D):
    rows=[comparison(D,CORE[2],base)for base in CORE[:2]]
    first,second=sorted(rows,key=lambda r:r['p'])
    first['holm']=min(1,2*first['p']);second['holm']=max(first['holm'],second['p'])
    return rows
def run():
    assert __debug__ and sys.argv[1:]==['--after-seal']
    assert (H/'提议齐备.json').exists()
    D=json.loads((H/'逐处复算.json').read_bytes())['articles']
    r={m:summarize(D,m)for m in next(iter(D.values()))['methods']}
    primary=holm(D)
    reader={k:[i for i in d['reader']if i is not None]for k,d in D.items()}
    blind=dict(n=sum(map(len,reader.values())),top=sum(map(sum,reader.values())),macro=avg([mean(v)for v in reader.values()if v]),
        both=r[CORE[0]]['pairs']['reader_both'])
    report=dict(n=len(D),reader=blind,main=primary,without_t16=holm({k:v for k,v in D.items()if k!='t16'}),
                moved=comparison(D,MOVE,CORE[2]),methods=r)
    print('reader',blind)
    for m in CORE+[MOVE,'c_T','s_T','w_Tqwen12','b_qwen12','a_T']:
        t=r[m];q=t['pairs']
        print(m,round(q['macro'],5),q['order'],q['both'],t['single']['top'],t['single']['three'],t['block']['count'])
        if m in CORE:print('local',t['local'],'trim',t['trim']['3']['pair'],t['trim']['3']['block'])
    for row in primary:print(row['base'],row['sign'],row['delta'],row['p'],row['holm'])
    output('分组结果',report)
if __name__=='__main__':run()
