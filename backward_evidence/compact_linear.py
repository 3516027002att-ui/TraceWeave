"""Exact dense ablation with cached linear masks, plus a joint switch.
No large-bloc integer multiplication or division to broadcast a reference.
"""
from functools import lru_cache
from collections import Counter
import future_compact as z
import future_joint as j
import continuation_fast as fast
import robust_logic as r

@lru_cache(28)
def dense_columns(free,n):
    """Repeat each byte string as one block per supplemental context."""
    width,block,flips,planes=fast.patterns(free)
    bits=(1<<(n*width))-1
    if free>=3:
        def clone(w):
            return int.from_bytes(w.to_bytes(width>>3,'little')*n,'little')
        spread=clone(1)
        columns=tuple(clone(w) for w in flips)
    else:
        spread=bits//block
        columns=tuple(z0*spread for z0 in flips)
    return width,block,flips,planes,bits,spread,columns

def linear(p,k,bodies,n1,stats):
    n=len(bodies)
    cols=list(r.lowbits(((1<<p.n)-1)^k))
    free=len(cols)
    if free>15 or n<<free>300000:raise r.Limit('dense lane cap')
    width,block,flips,planes,bits,spread,columns=dense_columns(free,n)
    slots=[0]*p.n
    for bit,y in zip(cols,columns):slots[bit.bit_length()-1]=y
    table,steps=fast.blocks(p,z.pack_inputs(bodies,width,block),bits,slots)
    wrong=invalid=0
    for i in range(0,len(table),2):
        a,b=table[i],table[i+1]
        invalid|=a&b
        if a:
            ref=a&spread
            wrong|=(a^((ref<<width)-ref)) if ref else a
        if b:
            ref=b&spread
            wrong|=(b^((ref<<width)-ref)) if ref else b
    invalid&=spread
    valid=wrong&~((invalid<<width)-invalid) if invalid else wrong
    any_bad=z.fold(wrong,n,width,block)
    compat=z.fold(valid,n,width,block) if valid!=wrong else any_bad
    one=compat if n1==n else z.fold(valid&((1<<(n1*width))-1),n1,width,block)
    bad=[wrong&block,one,compat,any_bad]
    best={x:fast.choose(x,k,cols,block,flips,planes) for x in set(bad)}
    stats.update(closure_steps=steps,closure_lanes=n*width,dense=1)
    return [best[x] for x in bad]

def run(pair,mode='mix4096'):
    p,g=pair
    k,base,steps=z.c.original(p)
    if z.c.conflicts(base)&1:raise ValueError('initial_conflict')
    stats=Counter(single_lanes=p.n+1,single_steps=steps,single_forced=k.bit_count())
    given=j.given(p,g,j.original_goal(p,base,g),stats)
    free=p.n-k.bit_count()
    if not free:out=[k]*4
    else:
        bodies,n1=j.contexts(p,k,base,'reduced')
        n=len(bodies)
        stats.update(contexts=n,one_contexts=n1,full_product=n<<free)
        if mode=='linear' or (mode.startswith('mix') and free<=15 and n<<free<=int(mode[3:])):
            out=linear(p,k,bodies,n1,stats)
        elif mode=='complete' and free<=15 and n<<free<=300000:
            out=linear(p,k,bodies,n1,stats)
        else:out,_=z.sparse(p,k,list(bodies),n1,stats,False,mode!='singles')
    return dict(zip(j.NAMES,[given]+out)),stats
