"""Exact multi-contract sign protection without expanding dense x input products.
All operations use source position IDs. Candidate coverage is always contractual.
"""
from collections import deque,Counter
import future_joint as j
import continuation_logic as c
import continuation_fast as fast
import robust_logic as r

def bounds(p,starts,one,switches):
    """Each input has a lower and an upper lane interleaved. Flip eligibility
    depends on its earliest contract. Pairs use 01 for lower, 10 for upper."""
    lo=one//3
    hi=lo<<1
    marks=[0]*len(p.names)
    q=deque()
    waiting=bytearray(len(p.rules))
    def put(a,z):
        if z&~marks[a]:
            marks[a]|=z
            for t in p.callers[a]:
                if not waiting[t]:
                    q.append(t)
                    waiting[t]=1
    for a,val in starts.items():put(a,val)
    for a,i,_ in p.facts:
        mask=switches[i]
        if not mask:put(a,one)
        else:
            put(a,one^(mask&lo))
            put(a^1,mask&hi)
    steps=0
    while q:
        t=q.popleft()
        waiting[t]=0
        body,h,slot,_=p.rules[t]
        z=one
        steps+=1
        for a,i in body:
            m=switches[i]
            if m:
                z&= (marks[a]&(~(m&lo)|marks[a^1])) | (marks[a^1]&m&hi)
            else:z&=marks[a]
            if not z:break
        if z:
            m=switches[slot]
            if m:
                put(h,z&~(m&lo))
                put(h^1,z&m&hi)
            else:put(h,z)
    pending=0
    for z in marks:pending|=z^(z>>1)
    return pending&lo,steps

def pack_inputs(bodies,width,block):
    starts={}
    for i,e in enumerate(bodies):
        u=block<<(i*width)
        for a in e:starts[a]=starts.get(a,0)|u
    return starts

def fold(x,n,width,block):
    if n<2:return x&block
    shift=width<<((n-1).bit_length()-1)
    while shift>=width:
        x|=x>>shift
        shift>>=1
    return x&block

def decode(bits,columns):
    return sum(columns[b.bit_length()-1] for b in r.lowbits(bits))

def solve_residual(p,contexts,force,stats,cert=False):
    """For these contexts only. The master contains all mandatory singletons
    (even if their witnessing contexts have already been certified)."""
    if not contexts or force==(1<<p.n)-1:return force,{}
    cols=list(r.lowbits(((1<<p.n)-1)^force))
    if len(cols)<=1:return force,{}
    n=len(contexts)
    if len(cols)<=14 and n<<len(cols)<=65536:
        width,block,flips,planes=fast.patterns(len(cols))
        allbits=(1<<(n*width))-1
        spread=allbits//block
        slots=[0]*p.n
        for z,b in zip(cols,flips):slots[z.bit_length()-1]=spread*b
        marks,s=fast.blocks(p,pack_inputs(contexts,width,block),allbits,slots)
        stats.update(residual_lanes=n*width,residual_steps=s,cubes=1)
        bad=0
        for m in marks:bad|=m^((m&spread)*block)
        active=fold(bad,n,width,block)
        answer=fast.choose(active,force,cols,block,flips,planes)
        if not cert:return answer,{}
        why={}
        candidate=force
        while True:
            remaining=bad
            for t in r.lowbits(candidate&~force):remaining&=~slots[t.bit_length()-1]
            if not remaining:break
            idx,local=divmod((remaining&-remaining).bit_length()-1,width)
            w=decode(local,cols)
            assert w and not candidate&w
            why[w]=contexts[idx]
            candidate=force|r.cover(tuple(why))[0]
        assert candidate==answer
        return answer,why
    # No guessed decisions. A single shared decision diagram manager covers
    # every disputed input. Distinct source coordinates retain their ordering.
    b=r.BDD(p.n)
    for x in r.lowbits(force):b.flips[x.bit_length()-1]=0
    root=0
    examples={}
    for e in contexts:
        m,s=r.propagate(c.shifted(p,e),1,b.flips,b.op,b.inv)
        stats['residual_bdd_steps']+=s
        z=0
        for i in m:z=b.union(z,b.inv(i) if b.zero[i] else i)
        if z:
            root=b.union(root,z)
            if cert:examples.setdefault(z,e)
    why={}
    answer=force|b.optimal(root)
    if cert:
        opt,cuts=b.cuts(root)
        assert force|opt==answer
        why={x:next(e for z,e in examples.items() if b.value(z,x)) for x in cuts}
    stats.update(bdds=1,residual_nodes=len(b.var),operations=b.ops)
    return answer,why

def dense(p,k,bodies,n1,stats):
    n=len(bodies)
    cols=list(r.lowbits(((1<<p.n)-1)^k))
    if len(cols)>15 or (n<<len(cols))>300000:raise r.Limit('packed domain')
    width,block,flips,planes=fast.patterns(len(cols))
    bits=(1<<(n*width))-1
    spread=bits//block
    slots=[0]*p.n
    for bit,z in zip(cols,flips):slots[bit.bit_length()-1]=z*spread
    table,steps=fast.blocks(p,pack_inputs(bodies,width,block),bits,slots)
    invalid=c.conflicts(table)&spread
    wrong=0
    for m in table:wrong|=m^((m&spread)*block)
    valid=wrong&~(invalid*block)
    bad=[wrong&block,fold(valid,n1,width,block) if n1==n else fold(valid&((1<<(n1*width))-1),n1,width,block),
         fold(valid,n,width,block),fold(wrong,n,width,block)]
    best={z:fast.choose(z,k,cols,block,flips,planes) for z in set(bad)}
    stats.update(closure_steps=steps,closure_lanes=n*width,dense=1)
    return [best[z] for z in bad]

def sparse(p,k,bodies,n1,stats,cert=False,interval=True):
    """Each live context is processed under the weakest applicable necessary
    locks. All stronger contracts contain these locks, even if chosen optimal
    masks later swap. An unresolved context remains for every relevant task."""
    n=len(bodies)
    cols=list(r.lowbits(((1<<p.n)-1)^k))
    width=len(cols)+1
    block=(1<<width)-1
    bits=(1<<(n*width))-1
    spread=bits//block
    slots=[0]*p.n
    for i,z in enumerate(cols,1):slots[z.bit_length()-1]=spread<<i
    table,steps=fast.blocks(p,pack_inputs(bodies,width,block),bits,slots)
    invalid=c.conflicts(table)&spread
    bad=0
    for m in table:bad|=m^((m&spread)*block)
    ok=bad&~(invalid*block)
    one=ok&((1<<(width*n1))-1)
    projected=[bad&block,one,ok,bad]
    forced=[k]+[k|decode(fold(x,n,width,block)>>1,cols) for x in projected[1:]]
    assert not bad&block and all(not (a&~b) for a,b in zip(forced,forced[1:]))
    stats.update(screen_lanes=n*width,screen_steps=steps,sparse=1)
    why=[]
    if cert:
        for x,f in zip(projected,forced):
            proofs=dict.fromkeys(r.lowbits(k),())
            for bit in r.lowbits(f&~k):
                w=x&slots[bit.bit_length()-1]
                proofs[bit]=bodies[((w&-w).bit_length()-1)//width]
            why.append(proofs)
    # Eligible scopes of each reduced input are a suffix of the four scopes.
    allmask=(1<<(2*n))-1
    invalid2=0
    for b in r.lowbits(invalid):invalid2|=3<<(2*((b.bit_length()-1)//width))
    levels=[3,((1<<(2*n1))-1)&~invalid2,allmask^invalid2,allmask]
    relevant=0
    flags=[0]*(p.n+1) # slot -1 is immutable
    for i,(force,available) in enumerate(zip(forced,levels)):
        free=((1<<p.n)-1)^force
        if free.bit_count()<=1:break
        active=available&~relevant
        if active:
            if interval:
                for t in r.lowbits(free):flags[t.bit_length()-1]|=active
            relevant|=active
    if not relevant:pending=0
    elif interval:
        pending,steps=bounds(p,pack_inputs(bodies,2,3),allmask,flags)
        stats.update(interval_lanes=2*n,interval_steps=steps)
        assert not pending&~relevant
    else:pending=relevant&(allmask//3)
    stats.update(disputed=pending.bit_count(),tested=relevant.bit_count()//2)
    solved={}
    result=[]
    for i,(force,available) in enumerate(zip(forced,levels)):
        mask=available&pending
        if mask and p.n-force.bit_count()>1:
            key=(force,mask)
            if key not in solved:
                targets=[bodies[(x.bit_length()-1)//2] for x in r.lowbits(mask)]
                solved[key]=solve_residual(p,targets,force,stats,cert)
            answer,w=solved[key]
            if cert:why[i].update(w)
            result.append(answer)
        else:result.append(force)
    return result,why

def run(pair,mode='auto',cert=False):
    p,g=pair
    k,base,steps=c.original(p)
    if c.conflicts(base)&1:raise ValueError('initial_conflict')
    stats=Counter(single_lanes=p.n+1,single_steps=steps,single_forced=k.bit_count())
    given=j.given(p,g,j.original_goal(p,base,g),stats)
    free=p.n-k.bit_count()
    proofs=[]
    if not free:
        out=[k]*4
        if cert:proofs=[dict.fromkeys(r.lowbits(k),()) for _ in range(4)]
    else:
        bodies,n1=j.contexts(p,k,base,'reduced')
        bodies=list(bodies)
        n=len(bodies)
        stats.update(contexts=n,one_contexts=n1,full_product=n<<free)
        if not cert and (mode=='dense' or (mode.startswith('auto') and
                free<=15 and n<<free<=(int(mode[4:]) if mode[4:] else 1024))):
            out=dense(p,k,bodies,n1,stats)
        else:out,proofs=sparse(p,k,bodies,n1,stats,cert,mode!='singles')
    ans=dict(zip(j.NAMES,[given]+out))
    if cert:return ans,stats,dict(zip(j.NAMES[1:],proofs))
    return ans,stats
