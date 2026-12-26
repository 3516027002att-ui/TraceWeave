"""Stronger all-edit x distinguishing-body baseline and compact exact alternative.
Only integer masks, no enumeration of future inputs beyond clause antecedents.
"""
from collections import deque,Counter
from functools import lru_cache
import continuation_logic as c
import robust_logic as r

def blocks(p,starts,one,slots):
    """Generic propagation on already packed common inputs."""
    marks=[0]*len(p.names)
    queue=deque()
    dirty=bytearray(len(p.rules))
    def put(i,z):
        if z&~marks[i]:
            marks[i]|=z
            for j in p.callers[i]:
                if not dirty[j]:
                    dirty[j]=1
                    queue.append(j)
    for a,z in starts.items():put(a,z)
    for a,i,_ in p.facts:
        if i<0 or not slots[i]:put(a,one)
        else:put(a,one^slots[i]);put(a^1,slots[i])
    steps=0
    while queue:
        j=queue.popleft();dirty[j]=0
        terms,h,m,_=p.rules[j]
        z=one
        steps+=1
        for a,i in terms:
            if i<0 or not slots[i]:z&=marks[a]
            else:z&=(marks[a]&~slots[i])|(marks[a^1]&slots[i])
            if not z:break
        if not z:continue
        if m<0 or not slots[m]:put(h,z)
        else:put(h,z&~slots[m]);put(h^1,z&slots[m])
    return marks,steps

@lru_cache(20)
def patterns(n):
    width=1<<n
    ones=(1<<width)-1
    flips=[]
    planes=[]
    for i in range(n):
        k=1<<i
        z=ones//((1<<(2*k))-1)*(((1<<k)-1)<<k)
        flips.append(z)
        j=0
        while z:
            if j==len(planes):planes.append(z);break
            planes[j],z=planes[j]^z,planes[j]&z
            j+=1
    return width,ones,tuple(flips),tuple(reversed(planes))

def choose(active,first,columns,ones,flips,planes):
    if not active:return first
    for i,x in enumerate(flips):active|=(active<<(1<<i))&x
    safe=ones^active
    assert safe&1
    for bits in planes:
        if cand:=safe&bits:safe=cand
    remove=safe.bit_length()-1
    for j,bit in enumerate(columns):
        if not remove>>j&1:first|=bit
    return first

def future(p,small=False):
    """P against every edit on E=empty and on relevant original/variant bodies.
    'small' peels off every forced gain *before* Cartesian packing and never
    instantiates a loss challenge on the body of a revised-only rule.
    """
    k,base,steps=c.original(p)
    stats=Counter(single_lanes=p.n+1,single_steps=steps,single_forced=k.bit_count())
    eager=bool(c.conflicts(base)&1)
    free=((1<<p.n)-1)^k
    if not free:return dict(atoms=k,compatible=0 if eager else k,any=k),stats
    if small:return compact(p,k,base,stats)
    if free.bit_count()>15:raise r.Limit('dense residual cap')
    cols=list(r.lowbits(free))
    size,block,flips,planes=patterns(len(cols))
    bodies=dict.fromkeys([()]+[z[0] for z in c.variants(p,k)])
    n=len(bodies)
    if n*size>300000:raise r.Limit('dense lane cap')
    allbits=(1<<(n*size))-1
    spread=allbits//block
    slots=[0]*p.n
    for i,z in zip(cols,flips):slots[i.bit_length()-1]=z*spread
    starts={}
    for j,body in enumerate(bodies):
        col=block<<(size*j)
        for a in body:starts[a]=starts.get(a,0)|col
    table,steps=blocks(p,starts,allbits,slots)
    stats.update(dense_lanes=n*size,dense_steps=steps,contexts=n,residual_worlds=size)
    invalid=c.conflicts(table)&spread
    wrong=0
    for m in table:wrong|=m^((m&spread)*block)
    # Fold ORs along the context dimension, leaving the low world block.
    def fold(z):
        half=1<<((n-1).bit_length()-1) if n>1 else 0
        while half:
            z|=z>>(size*half)
            half>>=1
        return z&block
    a=wrong&block
    d=fold(wrong)
    b=fold(wrong&~(invalid*block)) if invalid else d
    answers={x:choose(x,k,cols,block,flips,planes) for x in set([a,d,b])}
    return dict(atoms=answers[a],compatible=0 if eager else answers[b],any=answers[d]),stats

def compact(p,k,base,stats):
    """Classify each new consequence locally. For losses use exact masks only
    on original premises and the free variables that can still affect them.
    All reference, original-body x touching-singleton pairs share one traversal.
    """
    variants=list(c.variants(p,k))
    # Reserve a reference lane and a lane for each edit touching a given old body.
    contexts={}
    for b,h,x,g in variants:contexts[b]=contexts.get(b,0)|(0 if x else g)
    starts={}
    slots=[0]*p.n
    lanes={}
    offset=0
    for b,mask in contexts.items():
        ref=1<<offset
        sub=[]
        for bit in r.lowbits(mask):
            offset+=1
            sub.append((bit,1<<offset))
            slots[bit.bit_length()-1]|=1<<offset
        lanes[b]=ref,sub
        offset+=1
        value=(1<<offset)-ref
        for atom in b:starts[atom]=starts.get(atom,0)|value
    table,steps=blocks(p,starts,(1<<offset)-1,slots)
    stats.update(touch_lanes=offset,touch_steps=steps,contexts=len(contexts),variants=len(variants))
    invalid=c.conflicts(table)
    anyforce=compatforce=k
    gain=[set(),set(),set()]
    checks=[{}, {}, {}]
    for b,h,x,g in variants:
        ref,sub=lanes[b]
        safe=not invalid&ref
        if x:
            if table[h]&ref:continue
            if x&(x-1):
                gain[2].add(x)
                if safe:gain[1].add(x)
                if not base[h]&1 and all(base[t]&1 for t in b):gain[0].add(x)
            else:
                anyforce|=x
                if safe:compatforce|=x
        else:
            for bit,lane in sub:
                if bit&g and not table[h]&lane:
                    anyforce|=bit
                    if safe:compatforce|=bit
            focus=(b,h)
            checks[2][focus]=checks[2].get(focus,0)|g
            if safe:checks[1][focus]=checks[1].get(focus,0)|g
            if all(base[t]&1 for t in b):
                checks[0][(),h]=checks[0].get(((),h),0)|g
    answers={}
    cache={}
    for mode,forced,old,bad in zip(c.MODES,[k,compatforce,anyforce],checks,gain):
        if mode=='compatible' and c.conflicts(base)&1:
            answers[mode]=0
            continue
        old=tuple(key for key,group in old.items() if group&~forced)
        bad=tuple(x for x in sorted(bad) if not x&forced)
        key=forced,old,bad
        if key in cache:
            answers[mode]=cache[key]
            stats['reused']+=1
            continue
        if not old:
            answers[mode]=cache[key]=forced|r.cover(bad)[0]
            continue
        # Here all live source positions are free. Reuse a bit in all
        # instances even for universal rules with different entities.
        cols=list(r.lowbits(((1<<p.n)-1)^forced))
        bodies={b:j for j,b in enumerate(dict.fromkeys(b for b,h in old))}
        if len(cols)>11 or (1<<len(cols))*len(bodies)>40000:
            # Efficient fallback avoids a Cartesian blowup. Retain exactness.
            answers[mode]=cache[key]=c.solve(p,[mode])[0][mode][0]
            stats['symbolic_fallback']+=1
            continue
        size,block,flips,planes=patterns(len(cols))
        universe=(1<<(len(bodies)*size))-1
        spread=universe//block
        starts={}
        for b,j in bodies.items():
            for a in b:starts[a]=starts.get(a,0)|(block<<(j*size))
        slots=[0]*p.n
        for bit,z in zip(cols,flips):slots[bit.bit_length()-1]=z*spread
        table,steps=blocks(p,starts,universe,slots)
        stats.update(old_lanes=size*len(bodies),old_steps=steps,tests=len(old))
        wrong=0
        for b,h in old:wrong|=(~table[h]>>(size*bodies[b]))&block
        for x in bad:
            j=0
            for u,bit in enumerate(cols):
                if bit&x:j|=1<<u
            wrong|=1<<j
        assert not wrong&1
        answers[mode]=cache[key]=choose(wrong,forced,cols,block,flips,planes)
    return answers,stats
