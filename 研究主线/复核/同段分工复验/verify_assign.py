"""Open only after sealing. Check ranks, swaps and constrained assignments separately from the solver."""
import os,math,sys
from collections import Counter,defaultdict
from itertools import combinations
from functools import lru_cache
from cohort import HERE as H,read,dump,verify,MARK
from resume_receipts import validate_provider
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from check_choices import reserve,save

EPS=1e-8
CORE=['b_T','b_Tqwen0','b_Tqwen12']
MOVE='move_b_Tqwen12'
def sign(v):return int(v>EPS)-int(v< -EPS)
def close(x,y):return abs(x-y)<2e-10
def sumscore(X,y):return math.fsum(float(X[i,j])for i,j in enumerate(y))

def constrained(X,truth,allow,force=None,alternate=True):
    """Counts of remaining column identities. Optionally fix a specific row's column."""
    n=len(truth);cols=sorted(set(truth))
    freq=tuple(truth.count(c) for c in cols)
    @lru_cache(None)
    def value(rem,changed):
        i=n-sum(rem)
        if i==n:return 0. if changed or not alternate else -math.inf
        val=-math.inf
        for j,k in enumerate(rem):
            if not k:continue
            a=cols[j]
            if a not in allow[i] or (force and i==force[0] and a!=force[1]):continue
            cost=0 if force and i==force[0] else float(X[i,a])
            val=max(val,cost+value(rem[:j]+(k-1,)+rem[j+1:],changed or a!=truth[i]))
        return val
    ans=value(freq,False)
    value.cache_clear()
    return ans
def changeable(truth,allowed):
    C=set(truth)
    graph={c:{c}for c in C}
    for v,targets in zip(truth,allowed,strict=True):
        assert v in targets
        graph[v].update(C&targets)
    for w in sorted(C):
        for x in C:
            if w in graph[x]:graph[x]|=graph[w]
    return [any(v in graph[w] for w in (targets&C)-{v})for v,targets in zip(truth,allowed,strict=True)]
def can_change(truth,allowed,row):
    # Independent augmenting-path check. Copies of a column may be reused only up to its multiplicity.
    n=len(truth);matching={}
    def fill(i,seen):
        for j,a in enumerate(truth):
            if j in seen or a not in allowed[i]or(i==row and a==truth[i]):continue
            seen.add(j)
            if j not in matching or fill(matching[j],seen):
                matching[j]=i
                return True
        return False
    return all(fill(i,set())for i in range(n))
def local(X,truth,docmean):
    used=set(truth);allcols=[used]*len(truth)
    out=[]
    for i,a in enumerate(truth):
        rest={b:constrained(X,truth,allcols,(i,b),False)for b in sorted(used)}
        parts=[];G=None
        for avg in [np.zeros(X.shape[1]),docmean,X.mean(0)]:
            d=[];e=[];g=[]
            for b in sorted(used-{a}):
                offset=float(avg[a]-avg[b])
                d.append(float(X[i,a]-X[i,b])-offset)
                e.append(rest[a]-rest[b]+offset)
                g.append(d[-1]+e[-1])
            v=[min(d),min(e),min(g)]
            if G is None:G=v[-1]
            assert close(G,v[-1])and sign(G)==sign(v[-1])
            parts.append(v)
        out.append(parts)
    return out
def check_trim(X,truth,ordering,expected):
    result={}
    for top in (1,3,X.shape[1]):
        allow=[set(r[:top])for r in ordering]
        if any(j not in opts for j,opts in zip(truth,allow,strict=True)):
            result[top]=dict(status='missing');continue
        direct=changeable(truth,allow)
        assert direct==[can_change(truth,allow,i)for i in range(len(truth))]
        alt=constrained(X,truth,allow)
        if not any(direct):
            assert alt==-math.inf
            result[top]=dict(status='fixed',change=direct)
        else:
            assert math.isfinite(alt)
            gap=sumscore(X,truth)-alt
            if top==X.shape[1]:assert close(expected,gap)
            result[top]=dict(status={1:'win',0:'tie',-1:'loss'}[sign(gap)],change=direct,gap=gap)
    return {str(k)if k!=X.shape[1]else 'all':v for k,v in result.items()}
def groups(z):
    out=defaultdict(list)
    for i,r in enumerate(z):out[r['p']].append(i)
    return out
def grade_method(k,A,method,meta,info,reader,addr):
    z=meta['slots'];truth=[r['j']for r in z];m=meta['m']
    assert A.shape==(len(z),m) and np.isfinite(A).all()
    ranks=[sorted(range(m),key=lambda j:(-r[j],j))for r in A]
    fields=[r.index(j)+1 if j>=0 else 0 for r,j in zip(ranks,truth,strict=True)]
    if info is not None:assert fields==info['ranks']
    pairs=[];blocks=[];S=T=0
    for g,sites in groups(z).items():
        own=[truth[i]for i in sites];deltas=[];first=True
        for i,j in combinations(sites,2):
            a,b=truth[i],truth[j]
            if min(a,b)<0 or a==b:continue
            d=float((A[i,a]-A[i,b])-(A[j,a]-A[j,b]))
            ok=not(z[i]['risk']or z[j]['risk'])and z[j]['at']-z[i]['at']>=8
            same=z[i]['kind']==z[j]['kind']
            cap=not ({a,b}&set(addr['caprisk']))
            if info is not None:
                xi,xj,v,sign0,primary,stype=info['swaps'][S];S+=1
                assert (i,j,ok,same,sign(d))==(xi,xj,primary,stype,sign0) and close(d,v),(k,method,i,j)
            if method.startswith('a_'):assert d==0
            deltas.append(d)
            if not ok:continue
            pair=dict(p=g,i=i,j=j,a=a,b=b,margin=d,verdict=sign(d),same=same,first=first,clean=cap,
                both=fields[i]==fields[j]==1,three=max(fields[i],fields[j])<=3,
                reader=reader[i]['choice']==a and reader[j]['choice']==b)
            first=False
            if method in CORE:
                for cutoff in [1,3,m]:
                    true=max(fields[i],fields[j])<=cutoff
                    alt=b in ranks[i][:cutoff]and a in ranks[j][:cutoff]
                    pair['k'+('all'if cutoff==m else str(cutoff))]='missing'if not true else 'test'if alt else 'fixed'
            pairs.append(pair)
        if min(own)<0 or len(set(own))<2:continue
        X=A[sites];cols=set(own)
        best=constrained(X,own,[cols]*len(own))
        gap=sumscore(X,own)-best
        strict=all(t>EPS for t in deltas)
        if info is not None:
            q=info['assignments'][T];T+=1
            assert q['sites']==sites and q['p']==g and q['truth']==own
            assert q['best']!=own and sorted(q['best'])==sorted(own)
            assert close(sumscore(X,q['best']),best) and close(gap,q['gap'])
            assert (sign(gap),strict)==(q['verdict'],q['pair_strict'])
        if method.startswith('a_'):assert abs(gap)<EPS
        block=dict(p=g,sites=sites,verdict=sign(gap),margin=gap,pairs_win=strict,choice=all(fields[i]==1 for i in sites))
        if method in CORE:
            block['trim']=check_trim(X,own,[ranks[i]for i in sites],gap)
            block['local']=local(X,own,A.mean(0))
            assert sign(min(v[0][2]for v in block['local']))==sign(gap)
        blocks.append(block)
    if info is not None:assert len(info['swaps'])==S and len(info['assignments'])==T
    cutoff_ties=sum(abs(row[ordr[2]]-row[ordr[3]])<=EPS for row,ordr,j in zip(A,ranks,truth,strict=True)if j>=0)
    return dict(ranks=fields,pairs=pairs,blocks=blocks,swaps=len([1 for sites in groups(z).values()for i,j in combinations(sites,2)if min(truth[i],truth[j])>=0 and truth[i]!=truth[j]]),cutoff_ties=int(cutoff_ties))
def run():
    reserve()
    for tag in ['提议齐备','盲读齐备','指派核算封存','全体提议封存','移位分数封存','输入封存']:verify(H/(tag+'.json'))
    assert (H/'原件逐处.json').is_file()
    validate_provider(read(H/'指派核算/run.json'))
    data=read(H/'answers.json');addresses=read(H/'地址.json');readers=read(H/'盲读位置.json')
    judge=read(H/'指派核算/judge.json')
    assert set(data)==set(judge)==set(readers)==set(addresses)
    articles={};count=Counter()
    with np.load(H/'全体提议/combined.npz')as z,np.load(H/'移位分数/scores.npz')as move:
        for k,t in data.items():
            reserve()
            answers=[r['j']for r in t['slots']];R=readers[k]
            assert len(answers)==len(R) and all(-1<=j<t['m']for j in answers)
            for g,sites in groups(t['slots']).items():
                assert [(R[i]['p'],R[i]['i'])for i in sites]==[(g,j)for j in range(len(sites))]
            assert len(judge[k])==78
            article={}
            for method,entry in judge[k].items():
                r=grade_method(k,z[k+'_'+method],method,t,entry,R,addresses[k])
                article[method]=r
                count.update(dict(ranks=len(r['ranks']),swaps=r['swaps'],blocks=len(r['blocks'])))
                if method in CORE:
                    for block in r['blocks']:
                        count['change_checks']+=sum(len(q.get('change',[]))for q in block['trim'].values())
            article[MOVE]=grade_method(k,move[k+'_b_Tqwen12'],MOVE,t,None,R,addresses[k])
            assert len({len(m['pairs'])for m in article.values()})==1
            count['primary']+=len(article[CORE[0]]['pairs'])
            count['valid']+=sum(j>=0 for j in answers)
            count['invalid']+=answers.count(-1)
            count['readers']+=sum(item['choice']==j for item,j in zip(R,answers,strict=True)if j>=0)
            articles[k]=dict(methods=article,reader=[(int(item['choice']==j)if j>=0 else None) for item,j in zip(R,answers,strict=True)])
    assert count['primary']==271 and len(articles)==33 and count['ranks']==637*78
    print(dict(count));save('逐处复算',dict(summary=dict(count),articles=articles))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--after-seal']
    run()
