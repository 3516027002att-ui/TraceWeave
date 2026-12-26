"""Exact minimum sign protection under common future facts over a fixed ground domain.
All bits refer to source coordinates, not grounded copies. No neural decoder.
"""
from collections import Counter,deque,defaultdict
from types import SimpleNamespace
import flipworld_logic as f
import robust_logic as r

MODES=('atoms','compatible','any')

def seed_table(p,inputs,slots):
    """Bit j denotes a whole experiment (common facts E_j and edits X_j).
    Pass slots=None to compute the original. A touched rule never fires if
    slots='fixed' and any of its signs is left free.
    """
    bits=(1<<len(inputs))-1
    marks=[0]*len(p.names)
    todo=deque()
    queued=bytearray(len(p.rules))
    def put(a,m):
        if m & ~marks[a]:
            marks[a]|=m
            for j in p.callers[a]:
                if not queued[j]:
                    queued[j]=1
                    todo.append(j)
    static=slots is None
    fixed=isinstance(slots,int)
    for j,body in enumerate(inputs):
        for a in body:put(a,1<<j)
    for a,i,_ in p.facts:
        if i<0 or static:put(a,bits)
        elif fixed:
            if slots>>i&1:put(a,bits)
        else:
            put(a,bits^slots[i])
            put(a^1,slots[i])
    steps=0
    while todo:
        j=todo.popleft()
        queued[j]=0
        parts,h,k,group=p.rules[j]
        steps+=1
        if fixed and any(not slots>>s&1 for s in group):continue
        value=bits
        for a,i in parts:
            if i<0 or static or fixed:value&=marks[a]
            else:value&=(marks[a]&~slots[i])|(marks[a^1]&slots[i])
            if not value:break
        if not value:continue
        if k<0 or static or fixed:put(h,value)
        else:
            put(h,value&~slots[k])
            put(h^1,value&slots[k])
    return marks,steps

def conflicts(marks):
    bad=0
    for i in range(0,len(marks),2):bad|=marks[i]&marks[i^1]
    return bad

def original(p):
    """All singleton witnesses at E=empty. All goals, even as yet unasked."""
    _,marks,steps=f.solve(p,False)
    force=0
    for z in marks:force|=z^(-int(z&1))
    force=(force>>1)&((1<<p.n)-1)
    return force,marks,steps

def mutable(p,k):
    for a,i,_ in p.facts:
        if i>=0 and not k>>i&1:yield (),a,i,1<<i
    for parts,a,i,group in p.rules:
        mask=sum(1<<j for j in group)&~k
        if mask:yield parts,a,i,mask

def variants(p,k):
    """Only variants of one grounded clause at a time.
    A gain can always be witnessed without touching a second source.
    """
    for terms,h,i,group in mutable(p,k):
        initial=tuple(sorted({a for a,_ in terms}))
        yield initial,h,0,group
        x=group
        while x:
            body=tuple(sorted({a^int(j>=0 and x>>j&1) for a,j in terms}))
            yield body,h^int(i>=0 and x>>i&1),x,group
            x=(x-1)&group

def reduce_edges(seq):
    edges={}
    for x in sorted(seq,key=lambda x:(x.bit_count(),x)):
        if not any(x&y==y for y in edges):edges[x]=seq[x]
    return edges

def shifted(p,body):
    return SimpleNamespace(n=p.n,names=p.names,callers=p.callers,rules=p.rules,
                           facts=p.facts+[(a,-1,()) for a in body])

def residual(p,old,witness,stats):
    """Remove mandatory singletons, then prove via unchanged sources.
    Only unresolved heads require exact symbolic loss checks.
    An edited body is always evaluated in the *same* grounded theory.
    """
    force=sum(x for x in witness if x.bit_count()==1)
    unresolved=defaultdict(set)
    for (body,h),group in old.items():
        if group&~force:unresolved[body].add(h)
    stats.update(needed=sum(map(len,unresolved.values())),bodies=len(unresolved))
    if unresolved:
        inputs=list(unresolved)
        table,steps=seed_table(p,inputs,force)
        stats.update(core_steps=steps,core_lanes=len(inputs))
        todo={b:[h for h in heads if not table[h]>>j&1]
              for j,(b,heads) in enumerate(unresolved.items())}
        todo={b:v for b,v in todo.items() if v}
        stats.update(unproved=sum(map(len,todo.values())))
        if todo:
            # All remaining singleton losses under all distinct inputs in one scan.
            free=list(r.lowbits(((1<<p.n)-1)^force))
            width=len(free)
            chunk=(1<<width)-1
            slots=[0]*p.n
            for i,bit in enumerate(free):
                slots[bit.bit_length()-1]=((1<<(width*len(todo)))-1)//chunk<<i
            table,steps=seed_table(p,[b for b in todo for _ in free],slots)
            stats.update(loss_steps=steps,loss_lanes=len(free)*len(todo))
            for j,(body,targets) in enumerate(todo.items()):
                bad=0
                for h in targets:bad|=~table[h]
                for bit in r.lowbits((bad>>(j*width))&chunk):
                    x=free[bit.bit_length()-1]
                    witness.setdefault(x,body)
                    force|=x
            unresolved={b:[h for h in heads if old[b,h]&~force] for b,heads in todo.items()}
            unresolved={b:v for b,v in unresolved.items() if v}
            if unresolved:
                table,steps=seed_table(p,list(unresolved),force)
                stats.update(core_steps=steps,core_lanes=len(unresolved))
                unresolved={b:[h for h in heads if not table[h]>>j&1]
                            for j,(b,heads) in enumerate(unresolved.items())}
                unresolved={b:v for b,v in unresolved.items() if v}
        else:unresolved={}
    stats.update(forced=force.bit_count(),symbolic_contexts=len(unresolved))
    # Local gain cuts already constrain the exact master. For missing old
    # consequences seek only edits disjoint from the current optimal cover.
    extra=reduce_edges({x:b for x,b in witness.items() if not x&force})
    memo={}
    while True:
        keep,states=r.cover(tuple(sorted(extra,key=lambda x:(x.bit_count(),x))))
        keep|=force
        stats.update(cover_states=states)
        for body,targets in unresolved.items():
            if body not in memo:
                b=r.BDD(p.n)
                for bit in r.lowbits(force):b.flips[bit.bit_length()-1]=0
                marks,steps=r.propagate(shifted(p,body),1,b.flips,b.op,b.inv)
                root=0
                for h in targets:root=b.union(root,b.inv(marks[h]))
                assert not b.zero[root]
                memo[body]=b,root
                stats.update(nodes=len(b.var),bdd_steps=steps)
            b,root=memo[body]
            bad=b.counterexample(root,keep)
            if bad!=b.bad:
                assert bad and not bad&keep
                extra[bad]=body
                break
        else:break
    witnesses={x:witness[x] for x in r.lowbits(force)}
    witnesses.update(extra)
    return keep,witnesses

def solve(p,modes=MODES):
    """Solve once for a set of query contracts. Reuse the baseline and P-closures."""
    stats=Counter()
    k,base,steps=original(p)
    stats.update(single_steps=steps,single_lanes=p.n+1,single_forced=k.bit_count())
    conflict=bool(conflicts(base)&1)
    stats['original_conflict']=int(conflict)
    results={}
    start={x:() for x in r.lowbits(k)}
    if 'atoms' in modes:
        # No new fact: the original interpretation itself is the sole context.
        # Original singletons include all one-site gains and losses already.
        old={}
        gains=start.copy()
        for terms,h,i,group in mutable(p,k):
            if all(base[a]&1 for a,_ in terms):
                assert base[h]&1
                old[(),h]=old.get(((),h),0)|group
            if group.bit_count()==1:continue
            x=group
            while x:
                if (x&(x-1) and not base[h^int(i>=0 and x>>i&1)]&1 and
                    all(base[a^int(j>=0 and x>>j&1)]&1 for a,j in terms)):gains[x]=()
                x=(x-1)&group
        results['atoms']=residual(p,old,gains,stats)
    future=[m for m in modes if m!='atoms']
    if not future:return results,stats
    local=list(variants(p,k))
    ids={z:i for i,z in enumerate(dict.fromkeys(a[0] for a in local))}
    marks,steps=seed_table(p,list(ids),None)
    invalid=conflicts(marks)
    stats.update(local_checks=len(local),inputs=len(ids),excluded=invalid.bit_count(),input_steps=steps)
    cache={}
    for mode in future:
        if mode=='compatible' and conflict:
            results[mode]=(0,{})
            continue
        mask=invalid if mode=='compatible' else 0
        if mask in cache:
            results[mode]=cache[mask]
            stats['reused_modes']+=1
            continue
        old={}
        witness=start.copy()
        for body,h,x,group in local:
            j=ids[body]
            if mask>>j&1:continue
            if not x:old[body,h]=old.get((body,h),0)|group
            elif not marks[h]>>j&1:witness.setdefault(x,body)
        results[mode]=cache[mask]=residual(p,old,witness,stats)
    return results,stats

def direct(p,modes=MODES):
    """Exact baseline: for every residual edit, test every relevant body
    (including variant bodies) and all signed answers at that input.
    Pack all rows together. Only for small residuals.
    """
    first,base,steps=original(p)
    start={x:() for x in r.lowbits(first)}
    rest=((1<<p.n)-1)^first
    if rest.bit_count()>14:raise r.Limit('dense residual cap')
    contexts=[()]
    if any(m!='atoms' for m in modes):contexts=list(dict.fromkeys([()]+[t[0] for t in variants(p,first)]))
    worlds=[0]
    for bit in r.lowbits(rest):worlds+=[x|bit for x in worlds]
    width=len(worlds)
    if width*len(contexts)>250000:raise r.Limit('dense lane cap')
    block=(1<<width)-1
    spread=((1<<(width*len(contexts)))-1)//block
    slots=[0]*p.n
    for rank,bit in enumerate(r.lowbits(rest)):
        rlen=1<<rank
        pattern=block//((1<<(2*rlen))-1)*(((1<<rlen)-1)<<rlen)
        slots[bit.bit_length()-1]=pattern*spread
    table,work=seed_table(p,[z for z in contexts for _ in worlds],slots)
    wrong=0
    for m in table:wrong|=m^((m&spread)*block)
    invalid=conflicts(table)&spread
    answers={}
    for mode in modes:
        active=0
        for j,body in enumerate(contexts):
            if mode=='atoms' and body:continue
            if mode=='compatible' and invalid>>(j*width)&1:continue
            active|=wrong>>(j*width)&block
        if mode=='compatible' and invalid&1:answers[mode]=0;continue
        for i in range(rest.bit_count()):
            active|=(active<<(1<<i))&slots[list(r.lowbits(rest))[i].bit_length()-1]&block
        safe=block^active
        # Longest safe set, highest integer on ties.
        best=max((i for i in range(width) if safe>>i&1),key=lambda x:(x.bit_count(),x))
        answers[mode]=first|(rest^worlds[best])
    return answers,dict(steps=work+steps,lanes=len(contexts)*width,worlds=width,inputs=len(contexts))
