"""All exact error sets by group-mask × mention-mask DP. No native models."""
from priority_job import F,P,d,verify,sha,pin,anon
from pathlib import Path
from collections import Counter,defaultdict
from math import perm
import sys,psutil
target=P/'漏项权重程序1'
out=F/'masks.json'
before=F/'masks.lock.json'
KEYS=['T1','T2','S1','S2','H1','H2']
def calc(n,ids,lists):
    g=1+max(ids)
    # Bit (a*n+j) records whether edge a->j occurs in any path ending in this state.
    bits=[[sum(1<<i for i,k in enumerate(ids) if a==k and j not in lists[i])for j in range(n)]for a in range(g)]
    dp={(0,0):(1,0)}
    for j in range(n):
        nxt=dp.copy()
        for (used,bad),(count,edges) in dp.items():
            for a in range(g):
                if (used>>a)&1:continue
                key=(used|1<<a,bad|bits[a][j])
                ways,occ=nxt.get(key,(0,0))
                nxt[key]=(ways+count,occ|edges|1<<(a*n+j))
        dp=nxt
    exact={mask:v for (groups,mask),v in dp.items()if groups==(1<<g)-1}
    assert sum(c for c,e in exact.values())==perm(n,g)
    result=[]
    for mask,(c,edges)in sorted(exact.items()):
        if any(t!=mask and t&mask==t for t in exact):continue
        choices=[[j for j in range(n)if (edges>>(a*n+j))&1]for a in range(g)]
        assert all(choices)
        result.append([mask,c,choices])
    return result,exact
def from_verified():
    p=F/'verified.json'
    assert sha(p)=='8d42611dad8c2729c32638212b3bd41612db6b11ef4ff6e968ff6a6794b2fbcb'
    return d.read(p)['rows']
def data():
    verify()
    grouped=d.read(anon)
    rows=from_verified()
    output=[]
    for (n,ids,six),row in zip(grouped,rows,strict=True):
        assert ids==row['code']
        gold=row['truth']
        variants={}
        for lists,k in zip(six,KEYS,strict=True):
            ref=row['variants'][k]
            assert ref['short']==lists
            best,exact=calc(n,ids,lists)
            assert min(m.bit_count()for m in exact)==ref['m']
            h=sum(1<<i for i,a in enumerate(ids)if gold[a]not in lists[i])
            assert h in exact and h.bit_count()==ref['e']
            assert [row['ix'][i]for i in range(len(ids))if h>>i&1]==ref['miss']
            can=any(v==h for v,_,_ in best)
            assert can==all((h&t)!=t for t in exact if t!=h)
            if ref['m']==ref['e']:assert can
            witnesses=[m for m,_,_ in best if m!=h and m&h==m]
            assert bool(witnesses)!=can
            possible=[sorted({j for _,_,cs in best for j in cs[a]}) for a in range(len(gold))]
            # A data-independent check: any minimal mask is the minimum under 1/(r+1) versus 1.
            for m,c,cs in best:
                def val(mask):return (mask&m).bit_count()+(len(ids)+1)*(mask&~m).bit_count()
                assert all(val(t)>val(m)for t in exact if t!=m)
                assert (c==1)==all(len(x)==1 for x in cs)
            for a,r in enumerate(ref['groups']):
                wins=sorted({j for m,c,x in best if m.bit_count()==ref['m'] for j in x[a]})
                assert wins==[j for j,v in enumerate(ref['M'][a])if v==ref['m']]
            article=dict(best=best,publication=h,dominated_by=witnesses,same_mask_count=exact[h][0],
                         reachable=possible,mask_count=len(exact),solutions=perm(n,len(gold)))
            variants[k]=article
        output.append(variants)
    return output
def summarize(rows,o):
    stats={}
    for z in ['full','safe']:
        stats[z]={}
        for k in KEYS:
            by=defaultdict(Counter)
            for q,a in zip(rows,o,strict=True):
                if len(q['ix'])==1 or z=='safe'and set(q['ix'])&{477,478}:continue
                x,y=a[k],q['variants'][k]
                c=by[q['doc']]
                can=not x['dominated_by']
                uniq=x['same_mask_count']==1
                c.update(dict(para=1,equal_excluded=int(y['e']>y['m']),impossible=int(not can),
                     possible_tie=int(can and not uniq),unique=int(can and uniq),rescued=int(can and y['e']>y['m']),
                     one=int(y['e']==1),one_impossible=int(y['e']==1 and not can),
                     only_wrong=int(len(x['best'])==1 and not can and x['best'][0][1]==1),
                     zero_impossible=int(y['e']>0==y['m'])))
                if y['e']==1:assert can==(y['m']==1)
                for j,g in enumerate(y['groups']):
                    reachable=x['reachable'][j]
                    impossible=q['truth'][j]not in reachable
                    collateral=impossible and g['all_in']
                    assert not impossible or g['delta']>0
                    if can:assert not impossible
                    for name,v in dict(groups=True,lost=impossible,full=g['all_in'],collateral=collateral,
                        forced_bad=collateral and len(reachable)==1,correct_unique=not impossible and len(reachable)==1,
                        false_unique=impossible and len(reachable)==1,equal_bad=g['all_in']and g['delta']>0,
                        locked=collateral and g['locked']>0).items():
                        c[name]+=int(v);c[name+'_refs']+=int(v)*g['size']
            sums=sum(by.values(),Counter())
            stats[z][k]=dict(totals=dict(sums),articles={name:dict(x)for name,x in by.items()})
    return stats
def seals():
    return dict(job=sha(pin),program=sha(Path(__file__)),local=sha(F/'verified.json'),blind=sha(anon))
def compare(obj):
    receipt=d.read(target/'output/receipt.json')
    assert receipt['exit']==0 and receipt['source']==sha(target/'cue.py') and receipt['output']==sha(target/'output/cues.json')
    assert receipt['unchanged']and not receipt['extra']and receipt['run']==sha(target/'run.json')
    other=d.read(target/'output/cues.json')
    n=z=x=0
    for i,(row,v)in enumerate(zip(other,obj['rows'],strict=True)):
        for name,y in zip(KEYS,row,strict=True):
            assert v[name]['best']==y,(i,name)
            n+=1;z+=len(y);x+=sum(r[1]for r in y)
    print('matched',n,'minimal masks',z,'assignments with these masks',x)
if __name__=='__main__':
    assert __debug__
    mode,=sys.argv[1:]
    verify()
    if mode=='lock':
        d.write(before,dict(utc=d.utc(),files=seals()))
    else:
        assert d.read(before)['files']==seals() and sha(pin)=='4391d9721943d18916c61a5b087b1e47bf908114e557e0dc10d433d2bba1a2dd'
        if mode in ('check','run'):
            assert psutil.virtual_memory().available>2100*2**20
            results=data()
            obj=dict(rows=results,summary=summarize(from_verified(),results))
            if mode=='run':d.write(out,obj)
            assert d.read(out)==obj
            print(sha(out),psutil.Process().memory_info().peak_wset//2**20)
        elif mode=='compare':compare(d.read(out))
        elif mode=='show':
            cols='para equal_excluded impossible possible_tie unique rescued one one_impossible only_wrong groups full equal_bad collateral forced_bad locked'.split()
            print(*cols)
            for group,summary in d.read(out)['summary'].items():
                for k,v in summary.items():
                    print(group,k,*[v['totals'].get(name,0)for name in cols])
        else:raise ValueError(mode)
