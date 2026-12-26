"""Dev audit. Reattach complete numeric records inside one table without altering any source.
Compute sharp worst-case guarantees and confirmation costs. No statistical sampling.
"""
import json,sys,hashlib
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
from functools import cache
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def solve(group,value):
    # Independent assignment DP; costs are (matches of p, matches of row provenance).
    n=len(group)
    @cache
    def rec(rest):
        if not rest:return (0,0,())
        i=group[n-len(rest)]
        def cost(j):
            a,b,w=rec(tuple(x for x in rest if x!=j))
            return a+int(value[i]==value[j]),b+int(i==j),(j,*w)
        return min(cost(j)for j in rest)
    count,identity,attained=rec(tuple(group))
    m=max(Counter(value[i]for i in group).values())
    assert count==max(0,2*m-n) and identity==int(n==1)
    # Brute verify the cheapest confirmation for a fixed submission, allowing free inference by exclusion.
    for need in range(n+1):
        if any(len({value[x]for x in group if x not in check})<=1 for check in combinations(group,need)):break
    assert need==n-m
    return [identity,count,n-1,need],attained
def audit():
    p=D/'三表方向程序1/output/cues.json'
    v=D/'三表方向复核.json'
    assert sha(p)==load(v)['input']=='e6b0bd4363b272b96548f06b99726d5c6176b3060bee5c2117dd8b3ef0fe1c4e'
    assert load(v)['script']==sha(D/'tri_verify.py')
    output={'inputs':[sha(p),sha(v)],'script':sha(Path(__file__)),'data':{}}
    for name,table in load(p).items():
        rows=table['rows']
        vals={i:r[2]for i,r in enumerate(rows,1)}
        conflicts=set(load(v)['audit'][name]['F_p_rounding_conflicts'])
        output['data'][name]={}
        for k in ('printed','all','all+interval'):
            sig={i:tuple(r[5:6]if k=='printed' else r[5:])+((i in conflicts,) if k=='all+interval' else ()) for i,r in enumerate(rows,1)}
            groups=defaultdict(list)
            for i,vv in sig.items():groups[vv].append(i)
            totals=[0,0,0,0]
            perm={}
            for g in groups.values():
                metrics,vv=solve(g,vals)
                totals=[a+b for a,b in zip(totals,metrics,strict=True)]
                perm.update(zip(g,vv,strict=True))
            assert sorted(perm)==sorted(perm.values())==sorted(vals)
            assert all(sig[i]==sig[perm[i]]for i in perm)
            assert totals[0]==sum(i==j for i,j in perm.items()) and totals[1]==sum(vals[i]==vals[j]for i,j in perm.items())
            # Recompute each available pair mask after the signed row bindings have changed.
            for a,b,*masks in table['pairs']:
                sa,sb=rows[perm[a]-1],rows[perm[b]-1]
                for index,mask in enumerate(masks[:1]if k=='printed'else masks):
                    if mask is None:assert sa[index+5]is None and sb[index+5]is None
                    else:assert ''.join(str(int(x)+2*int(y))for x,y in zip(sa[index+5],sb[index+5],strict=True))==mask
            swappable=[(i,j)for i,j in combinations(vals,2)if sig[i]==sig[j]]
            different=sum(vals[i]!=vals[j]for i,j in swappable)
            print(name,k,'correct(provenance,p),confirm(provenance,p)',totals,'swaps/different',len(swappable),different)
            output['data'][name][k]={'groups':list(groups.values()),'bounds':totals,'assignment':[perm[i]for i in sorted(perm)],'swaps':[len(swappable),different]}
    return output
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['save'])
    x=audit()
    path=D/'换接下界.json'
    if sys.argv[1:]:
        with path.open('x',encoding='utf8')as f:json.dump(x,f,ensure_ascii=False,indent=1)
    if path.exists():assert x==load(path)
    print('u03 strongest',x['data']['u03']['all+interval']['assignment'])
