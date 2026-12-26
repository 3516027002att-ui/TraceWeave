"""Derive a robust deletion cover from only low-order mask responses, then audit."""
from collections import Counter
import json,sys
from itertools import combinations
import flipworld_logic as f
import flipworld_audit as a
import flipworld_lookup as look
from time import perf_counter_ns as now
OUT=a.BASE/'flipworld_cover_results.json'
HIGH=a.BASE/'flipworld_higher_results.json'
def select(row):
    raw=row['edits']
    active=[i for i,c in enumerate(raw) if c[-1]=='-']
    if not active:return None
    diff=0
    allbits=(1<<row['worlds'])-1
    for x,y in row['q'].values():
        x,y=int(x,16),int(y,16)
        diff|=(x^(-int(x&1)))|(y^(-int(y&1)))
    diff &= allbits
    keep=sum(1<<i for i,j in enumerate(active) if diff&(2<<j))
    edges=[]
    n=len(raw)
    for (a1,j),(a2,k) in combinations(enumerate(active),2):
        bit=1+n+j*(2*n-1-j)//2+k-j-1
        both=(1<<a1)|(1<<a2)
        if not keep&both and diff&(1<<bit):edges.append(both)
    # Exact minimum vertex cover by exhaustive branching on one uncovered edge.
    def cover(left):
        if not left:return 0
        low=left[0]&-left[0]
        choices=[v|cover([e for e in left if not e&v]) for v in (low,left[0]^low)]
        return min(choices,key=lambda x:(x.bit_count(),x))
    return [raw[i][4] for i in active],keep,edges,keep|cover(edges)
def trace_cancel(d,slots,keep):
    cls,sp,q=f.prepare(d)
    edits=next(x['edits'] for x in look.records() if x['id']==d['id'])
    changes=[f.Change(*x[:5],True) for x in edits if x[5]=='-']
    assert slots==[x.pos for x in changes]
    removed=[i for i in range(len(changes)) if not keep&(1<<i)]
    def explain(w):
        target=f.revised(cls,changes,w)
        reach=a.replay(target,target)
        return {k:f.STATE[int(g in reach)+2*int(f.dual(g) in reach)] for k,g in q.items()}
    orig=explain([])
    assert orig==explain(removed)
    for subset in combinations(removed,1):
        alt=explain(subset)
        for k in q:
            if orig[k]!=alt[k]:
                return dict(id=d['id'],qid=k,query=d['questions'][k]['question'],original=orig[k],
                            only=[slots[i] for i in subset],after_only=alt[k],delete_all=[slots[i] for i in removed],
                            after_all=orig[k],sources={slots[i]:d['theory'][slice(*sp[changes[i].source])] for i in removed})
def main():
    assert json.loads(a.OUT.read_text(encoding='utf8'))['index']==a.digest(a.INDEX)
    calculated={}
    total=0
    for row in look.records():
        t=now()
        result=select(row)
        total+=now()-t
        if result:calculated[row['id']]=result
    high=json.loads(HIGH.read_text(encoding='utf8'))
    assert high['lock']==a.digest(a.BASE/'flipworld_higher_lock.json')
    c=Counter()
    trace=[]
    candidates=[]
    for key,slots,single,pair,exact,robust,bad in high['trace']:
        pos,must,edges,keep=calculated.pop(key)
        assert pos==slots and single==must
        assert keep.bit_count()==robust.bit_count() and all(keep&x for x in bad)
        assert set(bad)=={1<<i for i in range(len(slots)) if must&(1<<i)}|set(edges)
        c['kept']+=keep.bit_count()
        c['edges']+=len(edges)
        c['docs']+=1
        if edges:c['docs_edges']+=1
        if exact.bit_count()<robust.bit_count():candidates.append((len(slots)-exact.bit_count(),key,slots,exact))
        trace.append([key,slots,must,edges,keep])
    assert not calculated
    example=None
    for size,docid,slots,exact in sorted(candidates):
        example=trace_cancel(next(x for x in a.read() if x['id']==docid),slots,exact)
        if example:break
    a.write(OUT,dict(index=a.digest(a.INDEX),high=a.digest(HIGH),script=a.digest(a.BASE/'flipworld_cover.py'),
        stats=c,time_ns=total,cancellation=example,columns=['doc','token_positions','required_single_mask','pair_edges','kept_mask'],trace=trace))
    print(c,total,example)
if __name__=='__main__':main()
