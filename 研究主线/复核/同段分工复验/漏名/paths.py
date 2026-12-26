"""Verify blind minimal certificate proposals by elementary exchange paths and cycles.
The plan() entry point reads anon.json only. grade() is separate and requires a sealed plan.
"""
import json,sys,math,hashlib
from collections import Counter,defaultdict
from itertools import permutations,combinations
from fractions import Fraction
from pathlib import Path
from functools import lru_cache
from datetime import datetime,timezone
D=Path(__file__).resolve().parent
sealed=D/'revisit.lock.json'
src=D/'anon.json'
planout=D/'checksets.json'
sealout=D/'checksets.lock.json'
receipt=D.parent/'回查位置程序1/output'
scorefile=D/'audited.json'
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,a):
    with p.open('x',encoding='utf8',newline='\n')as f:
        json.dump(a,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def pins():
    assert sha(sealed)=='b4fe9979c2fb4850cd8e769e83606a285f9c4769d779d1317d084bb5d77c0ad7'
    assert sha(src)==read(sealed)['hashes']['anon.json']
def solve(n,ids,lists):
    g=max(ids)+1
    w=[[sum(j not in ls for b,ls in zip(ids,lists)if b==a)for j in range(n)]for a in range(g)]
    # Rectangular assignment. Count via selecting the first edge of each group recursively.
    from scipy.optimize import linear_sum_assignment
    ii,jj=linear_sum_assignment(w)
    assert list(ii)==list(range(g))
    x=jj.tolist()
    m=sum(w[i][j]for i,j in enumerate(x))
    @lru_cache(maxsize=None)
    def dfs(a,used,res):
        if res<0:return 0
        if a==g:return int(res==0)
        if res<sum(min(row) for row in w[a:]):return 0
        # All unused columns with same cost on remaining rows are interchangeable.
        buckets={}
        for j in range(n):
            if not used>>j&1:
                key=tuple(row[j]for row in w[a:])
                buckets.setdefault(key,[]).append(j)
        return sum(len(b)*dfs(a+1,used|1<<b[0],res-key[0]) for key,b in buckets.items())
    t=dfs(0,0,m)
    assert t>0
    if t!=1:return [m,t,None,None,None]
    best={}
    empty=set(range(n))-set(x)
    for u in range(1,g+1):
        for walk in permutations(range(g),u):
            last=walk[-1]
            outputs=empty|({x[walk[0]]}if u>=2 else set())
            if not outputs:continue
            delta=sum(w[i][x[j]]-w[i][x[i]] for i,j in zip(walk,walk[1:]))
            value=delta+min(w[last][j]-w[last][x[last]]for j in outputs)
            assert value>0
            mask=sum(1<<i for i in walk)
            best[mask]=min(best.get(mask,10**9),value)
    def certificates(b):
        bad=sorted(mask for mask in best if best[mask]<=b and not any(
            q!=mask and q&mask==q and best[q]<=b for q in best))
        for num in range(g+1):
            choices=[]
            for tup in combinations(range(g),num):
                s=sum(1<<j for j in tup)
                if all(s&t for t in bad):choices.append(s)
            if choices:return [bad,sorted(choices)]
        raise AssertionError
    return [m,t,x,certificates(1),certificates(2)]
def plan():
    pins()
    return [[solve(n,ids,lists)for lists in six]for n,ids,six in read(src)]
def gold():
    assert sha(D/'verified.json')=='8d42611dad8c2729c32638212b3bd41612db6b11ef4ff6e968ff6a6794b2fbcb'
    return read(D/'verified.json')['rows']
def compare(table):
    a=read(receipt/'receipt.json')
    assert a['unchanged']and not a['extra']and a['exit']==0
    assert sha(receipt/'cues.json')==a['output'] and sha(receipt.parent/'cue.py')==a['source']
    assert sha(receipt.parent/'run.json')==a['run']and a['inputs']=={'anon.json':sha(src)}
    counts=Counter()
    for i,(ours,theirs)in enumerate(zip(table,read(receipt/'cues.json'),strict=True)):
        for j,(a,b)in enumerate(zip(ours,theirs,strict=True)):
            assert a==b,(i,j,a,b)
            counts.update(dict(cells=1,unique=int(a[1]==1)))
            if a[1]==1:
                for bad,audit in a[3:]:
                    counts.update(dict(minimal_bad=len(bad),minimal_audits=len(audit)))
    return dict(counts)
def grade(table):
    details=gold()
    assert len(table)==len(details)==408
    names=['T1','T2','S1','S2','H1','H2']
    result={}
    for q,items in zip(details,table,strict=True):
        for k,(m,t,x,u,w)in zip(names,items,strict=True):
            z=q['variants'][k]
            assert m==z['m'] and bool(t==1)==all(g['min'][0]==1 for g in z['groups'])
            if t==1:assert x==[g['min'][2]for g in z['groups']]
    for split in ['full','safe']:
        result[split]={}
        for j,k in enumerate(names):
            result[split][k]={}
            for budget in [1,2]:
                c=Counter();by=defaultdict(Counter);bad=[];saving=[]
                for row,items in zip(details,table,strict=True):
                    ix=row['ix']
                    if len(ix)<2 or (split=='safe'and 477 in ix):continue
                    m,t,x,r1,r2=items[j]
                    g=len(row['truth'])
                    a=by[row['doc']]
                    a.update(dict(para=1,groups=g))
                    if t>1:
                        a.update(dict(fullcheck=g,cost=g,tie=1))
                        continue
                    badsets,aud=(r1,r2)[budget-1]
                    # Prelocked lexicographic order of group lists, not random tie breaks.
                    test=min(aud,key=lambda mask:tuple(i for i in range(g)if mask>>i&1))
                    y=row['truth']
                    wrong=sum(1<<i for i in range(g)if x[i]!=y[i])
                    tcost=test.bit_count()
                    assert all(mk.bit_count()==tcost for mk in aud)
                    e=row['variants'][k]['e']
                    ok=e<=m+budget
                    hit=bool(wrong&test)
                    miss=bool(wrong and not hit)
                    assert not (ok and miss)
                    if ok and wrong:assert any(z&wrong==z for z in badsets)
                    stop=g if hit else tcost
                    random=1-Fraction(math.comb(g-wrong.bit_count(),tcost),math.comb(g,tcost))
                    a.update(dict(prop=1,offered=g,checked=tcost,all_forced=int(tcost==g),
                      right=int(not wrong),wrong=int(bool(wrong)),inbound=int(ok),bound_wrong=int(ok and wrong!=0),
                      outside=int(not ok),reject=int(hit),passed_wrong=int(miss),random=random,cost=stop,
                      saved=g-stop,safe_saved=(g-stop)*int(not miss),miss_saved=(g-stop)*int(miss),
                      wrong_groups=wrong.bit_count()*int(miss),any_tie=int(len(aud)>1),
                      least_detect=int(all(b&wrong for b in aud)),most_detect=int(any(b&wrong for b in aud))))
                    if miss:bad.append([ix,e,m,test,wrong,aud])
                    if g>stop:saving.append([ix,g-stop,int(miss)])
                for item in by.values():c.update(item)
                assert c['para']==(130 if split=='full'else 129)
                assert c['cost']+c['saved']==c['groups']and c['saved']==c['safe_saved']+c['miss_saved']
                assert c['wrong']==c['reject']+c['passed_wrong']==c['outside']+c['bound_wrong']
                def as_values(q):return {key:str(v)if isinstance(v,Fraction)else v for key,v in q.items()}
                result[split][k][str(budget)]=dict(total=as_values(c),articles={key:as_values(v)for key,v in by.items()},leaks=bad,savings=saving)
    return result
if __name__=='__main__':
    assert __debug__
    mode,=sys.argv[1:]
    pins()
    here=Path(__file__)
    if mode=='plan':
        assert not sealout.exists()and not planout.exists()
        write(planout,plan())
        write(sealout,dict(utc=datetime.now(timezone.utc).isoformat(),src=sha(src),planner=sha(here),sets=sha(planout)))
        print('sealed',sha(planout),sha(sealout))
    else:
        stamp=read(sealout)
        assert (stamp['src'],stamp['planner'],stamp['sets'])==(sha(src),sha(here),sha(planout))
        a=read(planout)
        if mode in ('compare','check','grade'):
            print('blind',compare(a))
        if mode in ('check','grade'):
            if mode=='check':assert a==plan()
            obj=grade(a)
            if mode=='grade':write(scorefile,obj)
            assert obj==read(scorefile)
            print('grade',sha(scorefile))
        if mode=='show':
            cols='prop right wrong bound_wrong reject passed_wrong least_detect most_detect random cost saved safe_saved all_forced'.split()
            print(*cols)
            for name,q in read(scorefile).items():
                for k,bb in q.items():
                    for b,r in bb.items():
                        print(name,k,b,*[r['total'].get(x,0)for x in cols])
