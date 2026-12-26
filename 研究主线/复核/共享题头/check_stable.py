"""Verify all possible completions by descending elimination, independent of subset enumeration."""
from check_shared import ROOT, verify, read, cli, union, aggregate
from check_cross import questions, fields, counts
from functools import lru_cache
from collections import Counter, defaultdict
import json


def bit(d):
    return 1 << (d-1)


@lru_cache(None)
def members(m):
    return tuple(d for d in range(1,8) if m & bit(d))


def signatures(hist,t,q):
    yes = set()
    other = set()
    for d,r in hist:
        if r & t:
            assert d > 0
            (yes if r & q else other).add(d)
    return tuple(sum(map(bit,s)) for s in (yes|other,yes,other))


@lru_cache(None)
def eligibility(b,m,d):
    """Smallest # of selected fields touched by d after maximizing the agreeing record set."""
    if not b & d:
        return 9
    F = union(3 ^ aggregate(d)) | b
    blockers = [z & b & d for z in members(m) if not (z & (F & ~d))]
    assert blockers
    if not all(blockers):
        return 9
    if any(all(z & j for z in blockers) for j in fields if j & b & d):
        return 1
    assert (d & b).bit_count()==2 and all(z & b for z in blockers)
    return 2


@lru_cache(None)
def eligible(b,m,n,k):
    return sum(bit(d) for d in members(n) if eligibility(b,m,d)<=k)


@lru_cache(None)
def check_one(b,lT,lQ,uT,uQ,uO,k):
    lo = eligible(b,lT,lQ,k)
    hi = eligible(b,uT,uQ,k)
    common = hi & lQ
    def greatest(allowed):
        # Retain every available non-q failure. Remove q-failures whenever they certify a positive.
        if lT & ~allowed:
            return None, []
        q = allowed & uQ
        fixed = uO & allowed
        log = []
        while True:
            m = fixed | q
            witnesses = eligible(b,m,q,k)
            if not witnesses:
                assert not (lT & ~m or lQ & ~q)
                return m,log
            log.append(witnesses)
            if witnesses & lQ:
                return None,log
            q &= ~witnesses
    worst,history = greatest(uT)
    if worst is None:
        smallest = -1
        assert lo and hi
    else:
        smallest = worst
        # Among failing completions minimize the binary mask numerically, MSB first.
        for d in reversed(members(worst)):
            r,_ = greatest(smallest & ~bit(d))
            if r is not None:
                smallest = r
        assert not common and not eligible(b,smallest,lQ | (smallest & ~uO),k)
    if k == 2:
        assert (worst is None) == bool(common)
    if k == 1:
        # Require a given exact fine address as the sole shared differing field.
        # Worst set includes all failures that leave that address intact.
        for j in fields:
            if not j & b:
                continue
            frozen = lT | sum(bit(z) for z in members(uT) if not z & j)
            def supports(d, mask):
                F = union(3 ^ aggregate(d)) | b
                visible = (F & ~d) | j
                return d & j and all(v & visible for v in members(mask))
            assert any(supports(d,frozen) for d in members(lQ)) == any(supports(d,uT) for d in members(lQ))
    return (lo,hi,common,smallest), tuple(history)


def main():
    verify(ROOT/'补全前.json')
    verify(ROOT/'补全封存.json')
    original=read(ROOT/'执行/shared.json')
    totals=defaultdict(Counter)
    example={}
    pairs=defaultdict(set)
    with (ROOT/'补全/stable.jsonl').open(encoding='utf8') as fp:
        for idx,(month,head,h,i,j,worlds,_) in enumerate(original):
            [actual] = [w for w in worlds if (w[0],w[1])==(month,h)]
            lower=counts(worlds,actual,0)[0]
            upper=counts(worlds,actual,2)[0]
            for t in range(1,64):
                for q in questions:
                    if not q&t:
                        continue
                    lt,lq,_=signatures(lower,t,q)
                    ut,uq,uo=signatures(upper,t,q)
                    for b in (3,5):
                        got=json.loads(next(fp))
                        assert got[:9]==[idx,t,q,b,lt,lq,ut,uq,uo], got[:9]
                        for k in (1,2):
                            result,hist=check_one(b,lt,lq,ut,uq,uo,k)
                            assert list(result)==got[8+k], (got,k,result)
                            l,u,both,fail = result
                            flags=dict(checks=True,lower=l!=0,upper=u!=0,endpoints=bool(l and u),
                                       universal=fail<0,uniform=bool(both),
                                       middle_gap=bool(l and u and fail>=0),
                                       switches=bool(not both and fail<0))
                            for band in ('six','four' if t<16 else 'extra',f'q{q}'):
                                label=f'{k}-{band}'
                                for flag,yes in flags.items():
                                    if yes:
                                        totals[label][flag]+=1
                            for tag in ('middle_gap','switches'):
                                if not flags[tag]:
                                    continue
                                name=f'{k}-{tag}'
                                pairs[name].add(idx)
                                ex=dict(row=got,location=[month,head,h,i,j],actual=actual,passes=list(hist))
                                example.setdefault(name,ex)
                                example.setdefault(name+f'-q{q}',ex)
            assert len(original)==396
        assert next(fp,None) is None
    old=read(ROOT/'换题头核对.json')['totals']
    for k in (1,2):
        for band,ns in [('four',16),('six',64)]:
            row=totals[f'{k}-{band}']
            for end,label in [(0,'lower'), (2,'upper')]:
                target=old[f'{end}-0-{ns}']
                assert row['checks']==target['checks']
                assert row[label]==target['direct']-(target['joint'] if k==1 else 0)
            print(k,band,dict(row))
    print({s:len(v) for s,v in pairs.items()})
    return dict(totals={k:dict(v) for k,v in totals.items()},pairs={s:sorted(v) for s,v in pairs.items()},examples=example)


if __name__=='__main__':
    cli(main)
