"""Single-document arrivals. Warm proof-cone cache never reuses unverified status."""
from collections import Counter
import robust_logic as r
import robust_prune as prune
import flipworld_logic as f

def low_from_packed(n,wrong):
    forced=(wrong>>1)&((1<<n)-1)
    unforced=((1<<n)-1)^forced
    pairs=[]
    rest=wrong>>(n+1)
    for i in range(n):
        length=n-i-1
        if unforced&(1<<i):
            row=(rest&((1<<length)-1))<<(i+1)
            for bit in r.lowbits(row&unforced):pairs.append((1<<i)|bit)
        rest>>=length
    extra,states=r.cover(tuple(pairs))
    return forced,forced|extra,states

def joint(p,g,mode='reuse'):
    """Sequential extension 1 -> 4 -> 8 -> all. Caller supplies the same signed Horn program."""
    answers={}
    stages=Counter()
    if mode=='rebuild':
        for i in (1,4,8,len(g)):
            keep,stats=prune.solve(p,g[:i],'pair')
            answers[min(i,len(g))]=keep
            stages.update(stats)
        return answers,stages
    size,marks,steps=f.solve(p)
    limit=(1<<size)-1
    stages.update(rows=size,steps=steps)
    previous=None
    last=None
    last_ok=None
    pos=0
    wrong=0
    for request in (1,4,8,len(g)):
        i=min(request,len(g))
        prev=pos
        for goal in g[pos:i]:
            for a in (goal,goal^1):
                v=marks[a]
                wrong|=v^(-int(v&1))
        pos=i
        wrong&=limit
        if wrong==previous:
            stages['same_low']+=1
        else:
            mandatory,proposed,states=low_from_packed(p.n,wrong)
            stages['master_states']+=states
            previous=wrong
        # A previously certified retention is still safe for old questions
        # when contained in the new candidate. Only new goals then need checking.
        if mode=='reuse' and last is not None and last&~proposed==0:
            goals=g[prev:i]
            stages.update(inherited=len(g[:prev]))
        else:goals=g[:i]
        if not goals:
            stages.update(bypass=1)
            result=proposed
        else:
            if mode=='reuse' and last_ok and last_ok[0]==proposed:
                current=last_ok[1]
                stages.update(reused_interval=1)
            else:
                current,count=r.propagate(p,7,[0 if proposed&(1<<j) else 4 for j in range(p.n)],
                      lambda u,x,y:x|y if u else x&y,lambda x:5 if x else 7)
                stages.update(steps=count,interval_builds=1)
                last_ok=(proposed,current)
            if all(current[x] in (0,7) and current[x^1] in (0,7) for x in goals):
                result=proposed
            else:
                # An old optimal solution isn't necessarily mandatory. Optimize all
                # current goals under only the proved mandatory singleton constraints.
                result,stats=prune.residual(p,g[:i],mandatory)
                stages.update(stats)
                stages['fallback']+=1
        answers[i]=result
        last=result
    return answers,stages
