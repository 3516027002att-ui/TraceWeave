"""Exact retention for distinct arrivals. CPU-only, pure integer masks."""
from collections import Counter
from collections import deque
from types import SimpleNamespace
import flipworld_logic as f
import robust_logic as r
import robust_prune as prune
import robust_stream as stream

def widths(g):
    return tuple(dict.fromkeys(min(x,len(g)) for x in (1,4,8,len(g))))

def packed(p,second):
    size,marks,steps=f.solve(p,pairs=second)
    limit=(1<<size)-1
    return [(v^(-int(v&1)))&limit for v in marks],marks,dict(rows=size,steps=steps,packed_rule_lanes=size*steps)

def incoming(p):
    """Indexed by unsigned atom. Both orientations read the same source list."""
    rows=[[] for _ in range(len(p.names)//2)]
    for a,i,_ in p.facts:rows[a>>1].append((a,i,(),-1))
    for j,(parts,a,i,_) in enumerate(p.rules):rows[a>>1].append((a,i,parts,j))
    return rows

def prove_new(back,wrong,marks,kept,goals,memo,stats):
    """Acyclic local must/may proof. A recursive obligation is not a proof.
    Successful obligations persist across an increase of the mandatory mask.
    """
    checks=calls=fast=0
    active=set()
    def fixed(a,want):
        nonlocal checks,calls,fast
        calls+=1
        if (marks[a]&1)!=want:return False
        if a in memo:
            fast+=1
            return True
        if (wrong[a]>>1)&~kept or a in active:return False
        active.add(a)
        ok=not want
        for h,slot,parts,j in back[a>>1]:
            checks+=1
            free=slot>=0 and not kept&(1<<slot)
            if want:
                if h!=a or free:continue
                for b,k in parts:
                    if not fixed(b,1) or (k>=0 and not kept&(1<<k) and not fixed(b^1,1)):break
                else:
                    ok=True
                    break
            else:
                if h!=a and not free:continue
                for b,k in parts:
                    if fixed(b,0) and (k<0 or kept&(1<<k) or fixed(b^1,0)):break
                else:
                    ok=False
                    break
        active.remove(a)
        if ok:memo.add(a)
        return ok
    pending=[g for g in goals if not (fixed(g,marks[g]&1) and fixed(g^1,marks[g^1]&1))]
    stats.update(back_source_checks=checks,obligations=calls,memo_reads=fast)
    return pending

def slice_program(p,back,goals,mandatory):
    """Closed under every still-enabled signed producer and antecedent.
    Variables keep original integer order to honor the same optimum tie break.
    """
    live=set()
    keep_rules=set()
    facts=[]
    pending=[a for g in goals for a in (g,g^1)]
    used=checks=0
    while pending:
        x=pending.pop()
        if x in live:continue
        live.add(x)
        for h,i,parts,j in back[x>>1]:
            checks+=1
            free=i>=0 and not mandatory&(1<<i)
            if h!=x and not free:continue
            if j<0:
                facts.append((h,i,()))
                if free:used|=1<<i
            elif j not in keep_rules:
                keep_rules.add(j)
                if free:used|=1<<i
                for b,k in parts:
                    pending.append(b)
                    if k>=0 and not mandatory&(1<<k):
                        pending.append(b^1)
                        used|=1<<k
    # A free fact can produce both orientations. Duplicate writes add nothing.
    small=SimpleNamespace(n=p.n,names=p.names,used=used,facts=list(dict.fromkeys(facts)),
        rules=p.rules,callers=[[j for j in row if j in keep_rules] if a in live else ()
                               for a,row in enumerate(p.callers)])
    return small,dict(cone_atoms=len(live),cone_rules=len(keep_rules),cone_variables=used.bit_count(),
                      cone_checks=checks,full_rules_at_fallback=len(p.rules),full_n_at_fallback=p.n)

def local_cube(q,goals,stats):
    """A small, closed conflict cone. Exact even with nonmonotone errors."""
    cols=list(r.lowbits(q.used))
    n=len(cols)
    size=1<<n
    one=(1<<size)-1
    flips=[0]*q.n
    masks=[]
    for i,bit in enumerate(cols):
        k=1<<i
        mask=((1<<k)-1)<<k
        k*=2
        while k<size:
            mask|=mask<<k
            k*=2
        flips[bit.bit_length()-1]=mask
        masks.append(mask)
    marks,steps=r.propagate(q,one,flips,lambda u,x,y:x|y if u else x&y,lambda x:one^x)
    wrong=0
    for a in goals:
        for y in (a,a^1):
            wrong|=marks[y]^one if marks[y]&1 else marks[y]
    assert not wrong&1
    extra=0
    cuts=[]
    while wrong:
        # A lower integer is never a strict superset of another lower-order
        # violation still feasible, as each subset has a smaller integer ID.
        row=(wrong&-wrong).bit_length()-1
        cut=sum(cols[i.bit_length()-1] for i in r.lowbits(row))
        assert cut and not cut&extra
        cuts.append(cut)
        extra,visits=r.cover(tuple(cuts))
        stats['master_states']+=visits
        # Keep the full bad table when a different minimum cover replaces the old one.
        if len(cuts)==1:all_wrong=wrong
        wrong=all_wrong
        for bit,mask in zip(cols,masks):
            if extra&bit:wrong&=~mask
    stats.update(local_rows=size,local_packed_lanes=size*steps,local_steps=steps,steps=steps,
                 extra_witnesses=len(cuts),high_witnesses=sum(v.bit_count()>=3 for v in cuts),
                 fallback=1,false_alarm=int(not cuts),local_calls=1)
    return extra,cuts

def resolve(p,back,goals,mandatory,stats,local=False):
    """Only the unresolved goals require symbolic propagation. Return real witnesses."""
    q,work=slice_program(p,back,goals,mandatory)
    stats.update(work)
    if local and work['cone_variables']<=10:
        extra,cuts=local_cube(q,goals,stats)
        return mandatory|extra,cuts
    b=r.BDD(p.n)
    for bit in r.lowbits(mandatory):b.flips[bit.bit_length()-1]=0
    b,root,_,steps=r.diagram(q,goals,b)
    extra,cuts=b.cuts(root)
    stats.update(b.stats())
    stats.update(steps=steps,symbolic_steps=steps,extra_witnesses=len(cuts),
                 high_witnesses=sum(v.bit_count()>=3 for v in cuts),fallback=1,
                 false_alarm=int(not cuts))
    assert not extra&mandatory
    return mandatory|extra,cuts

def joint_bounds(p):
    """Same scan for n+1 exact rows, unrestricted must/may extremal guards.
    All free signs can be present in the may lane, neither in the must lane.
    """
    n=p.n
    exact=(1<<(n+1))-1
    may=1<<(n+1)
    must=may<<1
    one=exact|may|must
    pos=[(exact^(1<<(i+1)))|may for i in range(n)]
    neg=[(1<<(i+1))|may for i in range(n)]
    marks=[0]*len(p.names)
    queue=deque()
    queued=bytearray(len(p.rules))
    def put(a,x):
        if x & ~marks[a]:
            marks[a]|=x
            for j in p.callers[a]:
                if not queued[j]:
                    queued[j]=1
                    queue.append(j)
    def write(a,i,x):
        if i<0:put(a,x)
        else:
            put(a,x&pos[i])
            put(a^1,x&neg[i])
    for a,i,_ in p.facts:write(a,i,one)
    steps=0
    while queue:
        j=queue.popleft()
        queued[j]=0
        parts,a,i,_=p.rules[j]
        value=one
        steps+=1
        for b,k in parts:
            if k<0:value&=marks[b]
            else:value&=(marks[b]&pos[k])|(marks[b^1]&neg[k])
            if not value:break
        if value:write(a,i,value)
    diff=[(v^(-int(v&1)))&exact for v in marks]
    constant={i for i,v in enumerate(marks) if not v or v&must}
    return diff,marks,dict(rows=n+1,steps=steps,packed_rule_lanes=(n+3)*steps,
                     constant_atoms=len(constant),extra_lanes=2),constant

def demand(p,g,stages,trace=False,bounds=False,local=False):
    if bounds:
        wrong,marks,work,memo=joint_bounds(p)
    else:
        wrong,marks,work=packed(p,False)
        memo=set()
    stats=Counter(work)
    back=incoming(p)
    stats.update(index_sources=len(p.facts)+len(p.rules))
    pending=[]
    ans={}
    proofs={}
    mandatory=prev=0
    for i in stages:
        for a in g[prev:i]:mandatory|=(wrong[a]|wrong[a^1])>>1
        stats['inherited']+=prev-len(pending)
        pending+=g[prev:i]
        pending=prove_new(back,wrong,marks,mandatory,pending,memo,stats)
        stats.update(unresolved=len(pending),singletons_at_stages=mandatory.bit_count())
        if pending:
            ans[i],cuts=resolve(p,back,pending,mandatory,stats,local)
        else:
            ans[i],cuts=mandatory,[]
        if trace:proofs[i]=list(r.lowbits(mandatory))+cuts
        prev=i
    if trace:return ans,stats,proofs
    return ans,stats

def lazy(p,g,stages,trace=False,bounds=False,send=False):
    """Backward Shannon expansion. Solve acyclic alternatives exactly.
    Unknown recursive edges fall back to least-fixpoint solving of their cone.
    A constant conditional proof stays true when more singletons become fixed.
    """
    if bounds:
        wrong,marks,work,stable=joint_bounds(p)
    else:
        wrong,marks,work=packed(p,False)
        stable=()
    stats=Counter(work)
    back=incoming(p)
    stats.update(index_sources=len(p.facts)+len(p.rules))
    # Entries are 0/1 for a proof of constancy, >=2 for a nonconstant diagram.
    cache={a:marks[a]&1 for a in stable}
    active=set()
    b=None
    checks=calls=hits=0
    def formula(a):
        nonlocal checks,calls,hits,b
        calls+=1
        if a in cache:
            hits+=1
            return cache[a]
        if a in active:return None
        active.add(a)
        total=0
        unknown=False
        for h,slot,parts,j in back[a>>1]:
            checks+=1
            free=slot>=0 and not mandatory&(1<<slot)
            if not free and h!=a:continue
            gate=1
            missing=False
            for y,k in parts:
                u=formula(y)
                if k>=0 and not mandatory&(1<<k):
                    v=formula(y^1)
                    if v is None or u is None:u=None
                    elif v!=u:
                        if b is None:b=r.BDD(p.n)
                        u=b.union(b.intersect(b.inv(b.flips[k]),u),b.intersect(b.flips[k],v))
                if u is None:missing=True
                elif not u:
                    gate=0
                    break
                elif u!=1:gate=u if gate==1 else b.intersect(gate,u)
                if not gate:break
            if not gate:continue
            if missing:
                unknown=True
                continue
            if free:
                if b is None:b=r.BDD(p.n)
                guard=b.flips[slot]
                if h==a:guard=b.inv(guard)
                gate=guard if gate==1 else b.intersect(gate,guard)
            if gate==1:total=1
            elif gate:total=gate if not total else b.union(gate,total)
            if total==1:break
        active.remove(a)
        if total!=1 and unknown:return None
        cache[a]=total
        return total
    mandatory=prev=0
    proofs={}
    ans={}
    pending=[]
    for i in stages:
        old=mandatory
        for a in g[prev:i]:mandatory|=(wrong[a]|wrong[a^1])>>1
        if old!=mandatory and b is not None:
            cache={x:y for x,y in cache.items() if y<2}
        stats['inherited']+=prev-len(pending)
        root=0
        unresolved=[]
        retry=[]
        for a in pending+g[prev:i]:
            u=formula(a)
            v=formula(a^1)
            if u is None or v is None:
                unresolved.append(a)
                retry.append(a)
                continue
            if u<2 and v<2:continue
            retry.append(a)
            for z in (u,v):
                if z>=2:root=b.union(root,b.inv(z) if b.zero[z] else z)
        if unresolved:
            q,work=slice_program(p,back,unresolved,mandatory)
            stats.update(work)
            if b is None:b=r.BDD(p.n)
            for bit in r.lowbits(mandatory):b.flips[bit.bit_length()-1]=0
            b,other,items,steps=r.diagram(q,unresolved,b)
            root=b.union(root,other)
            stats.update(steps=steps,symbolic_steps=steps,cycle_fallback=1,cycle_queries=len(unresolved))
        if root:
            extra,cuts=b.cuts(root)
            stats.update(extra_witnesses=len(cuts),high_witnesses=sum(v.bit_count()>=3 for v in cuts),fallback=1)
            ans[i]=mandatory|extra
        else:
            cuts=[]
            ans[i]=mandatory
        if trace:proofs[i]=list(r.lowbits(mandatory))+cuts
        pending=retry
        prev=i
    stats.update(back_source_checks=checks,obligations=calls,memo_reads=hits)
    if b is not None:stats.update(b.stats())
    if trace:return ans,stats,proofs
    if send:return ans,stats,marks
    return ans,stats

def shared(p,g,stages,second,send=False):
    """Packed singleton or pair baseline, upper bound cached across arrivals."""
    wrong,marks,work=packed(p,second)
    stats=Counter(work)
    previous=None
    cached=None
    last=None
    prev=bad=0
    ans={}
    for i in stages:
        for a in g[prev:i]:bad|=wrong[a]|wrong[a^1]
        if previous!=bad:
            if second:
                mandatory,k,ms=stream.low_from_packed(p.n,bad)
                stats['master_states']+=ms
            else:k=mandatory=bad>>1
            previous=bad
        if last is not None and not last&~k:
            active=g[prev:i]
            stats['inherited']+=prev
        else:active=g[:i]
        if cached!=k:
            z,s=r.propagate(p,7,[0 if k&(1<<j) else 4 for j in range(p.n)],
                      lambda u,x,y:x|y if u else x&y,lambda x:5 if x else 7)
            stats.update(steps=s,interval_builds=1,interval_steps=s)
            cached=k
        todo=[x for x in active if z[x] not in (0,7) or z[x^1] not in (0,7)]
        if todo:
            # A pair cover need not be mandatory. Old proofs under extra bits can expire.
            last,extra=prune.residual(p,g[:i] if second else todo,mandatory)
            stats.update(extra)
            stats['fallback']+=1
        else:last=k
        ans[i]=last
        prev=i
    if send:return ans,stats,marks
    return ans,stats

def exhaustive(p,g,stages):
    """One packed all-world scan. Reuse both marks and weight planes for every prefix."""
    if p.n>20:raise r.Limit('cube n>20')
    size=1<<p.n
    one=(1<<size)-1
    flips=[]
    for i in range(p.n):
        k=1<<i
        z=((1<<k)-1)<<k
        k*=2
        while k<size:
            z|=z<<k
            k*=2
        flips.append(z)
    marks,steps=r.propagate(p,one,flips,lambda u,x,y:x|y if u else x&y,lambda x:one^x)
    stats=Counter(rows=size,steps=steps,packed_rule_lanes=steps*size)
    planes=[]
    bad=prev=0
    ans={}
    for i in stages:
        old=bad
        for goal in g[prev:i]:
            for a in (goal,goal^1):
                z=marks[a]
                bad|=one^z if z&1 else z
        if not bad:k=0
        elif bad!=old:
            if not planes:
                for v in flips:
                    j=0
                    while v:
                        if j==len(planes):planes.append(v);break
                        planes[j],v=planes[j]^v,planes[j]&v
                        j+=1
            for j,z in enumerate(flips):bad|=(bad<<(1<<j))&z
            safe=one^bad
            for v in reversed(planes):
                if x:=safe&v:safe=x
            k=((1<<p.n)-1)^(safe.bit_length()-1)
            stats['closures']+=1
        ans[i]=k
        prev=i
    return ans,stats

def run(p,g,stages,arm):
    if arm=='demand':return demand(p,g,stages)
    if arm=='lazy':return lazy(p,g,stages)
    if arm=='fused':return demand(p,g,stages,bounds=True)
    if arm=='proof':return lazy(p,g,stages,bounds=True)
    if arm=='local':return demand(p,g,stages,bounds=True,local=True)
    if arm=='cube':return exhaustive(p,g,stages)
    if arm in ('single','pair'):return shared(p,g,stages,arm=='pair')
    if arm in ('fresh_single','fresh_pair','separate'):
        ans={}
        stats=Counter()
        last=k=0
        for i in stages:
            if arm=='separate':
                for a in g[last:i]:
                    one,work=prune.solve(p,[a],'single')
                    k|=one
                    stats.update(work)
            else:
                k,work=prune.solve(p,g[:i],arm.split('_')[1])
                stats.update(work)
            ans[i]=k
            last=i
        return ans,stats
    raise ValueError(arm)
