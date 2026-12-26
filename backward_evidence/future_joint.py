"""Reuse exact sign propagation across simultaneous protection requests.
For a fixed edit x, a disagreement on the empty supplement already suffices
for *every* all-atom contract if P has a consistent initial closure. Otherwise
both programs derive F=P(empty) and we may remove F from every supplement.
"""
from collections import Counter
import continuation_logic as c
import continuation_fast as fast
import continuation_one as single
import robust_logic as r
import robust_prune as rp

NAMES=('given','atoms','one','compatible','any')
ARMS=['separate','union','reduced','cone']
def original_goal(p,marks,g):
    mask=0
    for a in g:
        for i in (a,a^1):
            z=marks[i]
            mask|=z^(-int(z&1))
    return (mask>>1)&((1<<p.n)-1)
def given(p,g,k,stats):
    if k==(1<<p.n)-1:return k
    todo,steps=rp.uncertain(p,g,k)
    stats['given_steps']=steps
    stats['given_lanes']=3
    if todo:
        ans,w=rp.residual(p,todo,k)
        stats.update(given_bdd_steps=w['steps'],given_nodes=w['nodes'],given_ops=w['operations'])
        return ans
    return k
def relevant(p,k,base):
    """Backward closure through unchanged producers, stopping at F.
    Seed at every possible *new* premise of a remaining editable source.
    """
    live=set()
    prev={}
    for terms,h,i,group in p.rules:
        if any(not k>>j&1 for j in group):
            for a,t in terms:
                if not base[a]&1:live.add(a)
                if t>=0 and not k>>t&1 and not base[a^1]&1:live.add(a^1)
        else:
            prev.setdefault(h,[]).append(terms)
    todo=list(live)
    for a in todo:
        for terms in prev.get(a,()):
            for b,t in terms:
                if b not in live and not base[b]&1:
                    todo.append(b)
                    live.add(b)
    return live
def contexts(p,k,base,mode):
    """First 'single_count' rows are empty and admissible candidates for one.
    Any other body may be used for the two unbounded contracts.
    """
    if mode=='union':
        vals={():None}
        vals.update(((a,),None) for a,row in enumerate(p.callers) if row)
        length=len(vals)
        vals.update((b,None) for b,h,x,m in c.variants(p,k))
    else:
        reach=relevant(p,k,base) if mode=='cone' else range(len(p.names))
        vals={():None}
        vals.update(((a,),None) for a in reach if p.callers[a] and not (base[a]|base[a^1])&1)
        length=len(vals)
        # Enumerate premise polarities only. Head signs do not change the input.
        free=((1<<p.n)-1)^k
        for terms,h,i,group in p.rules:
            if not any(free>>j&1 for j in group):continue
            bodies=[()]
            for a,t in terms:
                if t>=0 and free>>t&1:
                    bodies=[b+(z,) if not base[z]&1 else b for b in bodies for z in (a,a^1)]
                elif not base[a]&1:
                    bodies=[b+(a,) for b in bodies]
            for b in bodies:vals[tuple(sorted(set(b)))]=None
    return vals,length
def joint(p,g,mode='reduced'):
    k,base,steps=c.original(p)
    if c.conflicts(base)&1:raise ValueError('initial_conflict')
    stats=Counter(single_lanes=p.n+1,single_steps=steps,single_forced=k.bit_count())
    out={'given':given(p,g,original_goal(p,base,g),stats)}
    free=((1<<p.n)-1)^k
    if not free:
        out.update(dict.fromkeys(NAMES[1:],k))
        return out,stats
    cols=list(r.lowbits(free))
    if len(cols)>15:raise r.Limit('joint residual cap')
    size,block,flips,planes=fast.patterns(len(cols))
    bodies,n1=contexts(p,k,base,mode)
    n=len(bodies)
    if n*size>300000:raise r.Limit('joint lane cap')
    universe=(1<<(n*size))-1
    spread=universe//block
    slots=[0]*p.n
    for bit,z in zip(cols,flips):slots[bit.bit_length()-1]=z*spread
    starts={}
    for j,b in enumerate(bodies):
        bits=block<<(size*j)
        for a in b:starts[a]=starts.get(a,0)|bits
    table,steps=fast.blocks(p,starts,universe,slots)
    stats.update(closure_lanes=size*n,closure_steps=steps,contexts=n,one_contexts=n1,
                 worlds=size,weighted_checks=size*n*steps+(p.n+1)*stats['single_steps'])
    bad=0
    invalid=0
    for j in range(0,len(table),2):
        a,b=table[j],table[j^1]
        invalid|=a&b
        bad|=(a^((a&spread)*block))|(b^((b&spread)*block))
    ok=bad&~((invalid&spread)*block)
    def fold(z):
        shift=(1<<((n-1).bit_length()-1))*size if n>1 else 0
        while shift>=size:
            z|=z>>shift
            shift>>=1
        return z&block
    unbounded=fold(bad)
    valid=unbounded if ok==bad else fold(ok)
    one=valid if n==n1 else fold(ok&((1<<(n1*size))-1))
    masks=[bad&block,one,valid,unbounded]
    best={z:fast.choose(z,k,cols,block,flips,planes) for z in set(masks)}
    out.update(zip(NAMES[1:],[best[z] for z in masks]))
    return out,stats

def separate(p,g):
    """Reuse three domains with the strongest bit-packed solver; one further
    packed solver for the single supplement, plus the existing given solver."""
    m,w=fast.future(p,False)
    k,why,v=single.one(p)
    q,u=rp.solve(p,g)
    m.update(given=q,one=k)
    v.update(w)
    v['given_steps']=u['steps']
    v['given_lanes']=p.n+4
    v['given_nodes']=u['nodes']
    v['given_ops']=u['operations']
    return m,v
def run(pair,mode):
    p,g=pair
    if mode=='separate':return separate(p,g)
    return joint(p,g,mode)
