"""Structured, branch-scoped incremental logic. Standard library, no model.

Precondition: events and query IDs are already extracted. Inputs are a program,
not raw prose. Every query must return a ternary value AND the exact ordered
IDs of the records consulted by the specified evaluation semantics. A tombstone
means unknown, and remains a cited record. Prefix events have globally unique
IDs, followed by disjoint monotone IDs for interleaved branch-local edits.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import random


@dataclass(frozen=True,slots=True)
class Program:
    kind: str
    n: int
    k: int
    rounds: int
    prefix: tuple
    actions: tuple

    def key(self):
        return f"{self.kind}_n{self.n}_k{self.k}_r{self.rounds}"

    def digest(self):
        return sha256(repr((self.prefix,self.actions)).encode()).hexdigest()


def program(kind,n,k,rounds,seed=843671):
    """At issue i, fields 4i..4i+3 are source A, B, selector, local inversion.

    A shared assumption at 4n is an inversion of each local interpretation. A
    global edit reaches all n outputs. Each edit replaces one field with a new
    record, even when its value is unchanged. Values in {0,1,None}. IDs are >0.
    All branch streams use the same round-to-query schedule, interleaved by time.
    """
    assert n>=8 and k>=1 and rounds>0
    prefix=[]
    for i in range(n):
        for v in (i%2,1-i%2,(i//2)%2,(i//4)%2):
            prefix.append((len(prefix),(v,len(prefix)+1)))
    prefix.append((4*n,(0,4*n+1)))
    actions=[]
    streams=[random.Random(seed+104729*j) for j in range(k)]
    all_ids=tuple(range(n))
    for t in range(rounds):
        for b,rng in enumerate(streams):
            hot=(t//8)%8
            if kind in ("fan_one","fan_all"):
                slot,v=4*n,1-t%2
                ask=all_ids if kind=="fan_all" else (hot,)
            elif kind=="mixed":
                action=t%12
                x,y=rng.randrange(n),rng.randrange(n)
                dec=(b+t//12)%2
                # One hot issue per block of eight queries, plus cold requests.
                f,j,v=(
                    (2,hot,dec), (dec,hot,1-dec), (1-dec,hot,1),
                    (3,hot,dec), (dec,hot,None), (2,hot,1-dec),
                    (2,x,None), (1,x,rng.randrange(2)), (3,y,None),
                    (3,x,dec), (2,x,dec), (0,y,dec)
                )[action]
                slot=4*j+f
                if t%32==31:
                    slot,v=4*n,dec
                ask=(hot,) if t%8!=7 else ((139*t+7)%n,)
            elif kind=="cold":
                slot,v=rng.randrange(4*n),rng.choice([0,1,None])
                ask=((139*t+7)%n,)
            elif kind=="hot":
                slot,v=4*rng.randrange(1,n)+rng.randrange(4),rng.choice([0,1,None])
                ask=(0,)
            elif kind=="churn":
                # Every branch changes every field before touching it again.
                slot=t%(4*n+1)
                v=(t//(4*n+1)+b+slot)%2
                ask=(((slot//4)%n),)
            elif kind=="fuzz":
                slot=rng.randrange(4*n+1)
                v=rng.choice([None,0,1])
                ask=tuple(rng.sample(range(n),rng.randint(1,min(n,8))))
            else:
                raise ValueError(kind)
            uid=len(prefix)+t*k+b+1
            actions.append((b,slot,(v,uid),ask))
    return Program(kind,n,k,rounds,tuple(prefix),tuple(actions))


def oracle(p):
    """Independent reference: search current branch history backwards, no index.

    The proof is (selector_id, vote_id_or_0, local_id, assumption_id). The
    two inversion operations are defined here without using engine procedures.
    """
    latest = dict(p.prefix)
    histories=[[] for _ in range(p.k)]
    def field(history,key):
        for name,value in reversed(history):
            if name==key:
                return value
        return latest[key]
    records=[]
    for branch,key,event,queries in p.actions:
        history=histories[branch]
        history.append((key,event))
        result=[]
        for i in queries:
            route,rid=field(history,4*i+2)
            local,lid=field(history,4*i+3)
            global_,gid=field(history,4*p.n)
            if route is None:
                vote,vid=None,0
            else:
                vote,vid=field(history,4*i+(1 if route else 0))
            if None in (vote,local,global_):
                out=None
            else:
                out=vote if local==global_ else 1-vote
            result.append((out,rid,vid,lid,gid))
        records.append(tuple(result))
    return records


def initial(prefix):
    state=[None]*len(prefix)
    for key,event in prefix:
        state[key]=event
    return state


def source(root,delta,i):
    route,rid=delta.get(4*i+2) or root[4*i+2]
    if route is None:
        return None,rid,0
    vote,vid=delta.get(4*i+route) or root[4*i+route]
    return vote,rid,vid


def invert(answer,record):
    x,flag=answer[0],record[0]
    return (None if x is None or flag is None else x^flag,*answer[1:],record[1])


def read_all(state,i):
    route,rid=state[4*i+2]
    if route is None:
        vote,vid=None,0
    else:
        vote,vid=state[4*i+route]
    local,lid=state[4*i+3]
    common,gid=state[-1]
    val=None if None in (vote,local,common) else vote ^ local ^ common
    return val,rid,vid,lid,gid


class Replay:
    """Refold all visible records, evaluate all outputs, then select answers."""
    def __init__(self,p):
        self.p=p
        self.history=[[] for _ in range(p.k)]
        self.counts=Counter()

    def step(self,b,key,event,ask):
        history=self.history[b]
        history.append((key,event))
        fields=initial(self.p.prefix)
        for s,v in history:
            fields[s]=v
        answers=[read_all(fields,i) for i in range(self.p.n)]
        self.counts['event_reads']+=len(fields)+len(history)
        self.counts['routes']+=self.p.n
        self.counts['locals']+=self.p.n
        self.counts['outputs']+=self.p.n
        self.counts['field_reads']+=3*self.p.n+sum(a[2]!=0 for a in answers)
        return tuple(answers[i] for i in ask)

    def slots(self):
        # Includes the log plus peak temporary fields and answers, no query results.
        return dict(source_slots=len(self.p.prefix)+sum(map(len,self.history)),
                    retained_nodes=0,peak_extra_slots=len(self.p.prefix)+self.p.n)


class CopyDirect:
    """Fast baseline. Build prefix once, shallow-copy flat fields, no derived cache."""
    def __init__(self,p):
        root=initial(p.prefix)
        self.data=[root]+[root.copy() for _ in range(p.k-1)]
        self.counts=Counter(event_reads=len(root),copied_slots=len(root)*(p.k-1))

    def step(self,b,key,event,ask):
        x=self.data[b]
        x[key]=event
        c=self.counts
        c['event_reads']+=1
        ret=tuple(read_all(x,i) for i in ask)
        c['routes']+=len(ret)
        c['locals']+=len(ret)
        c['outputs']+=len(ret)
        c['field_reads']+=3*len(ret)+sum(a[2]!=0 for a in ret)
        return ret

    def slots(self):
        return dict(source_slots=sum(map(len,self.data)),retained_nodes=0,peak_extra_slots=0)


class CopyEager:
    """Incremental baseline. Build the full prefix DAG only once, shallow fork.

    Changes to an unselected vote stop immediately. Other edits only propagate
    through the affected suffix. Global edits update every published output.
    """
    def __init__(self,p):
        root=initial(p.prefix)
        self.n=p.n
        a=[source(root,{},i) for i in range(p.n)]
        d=[invert(v,root[4*i+3]) for i,v in enumerate(a)]
        fixed=root[-1]
        f=[invert(v,fixed) for v in d]
        original=(root,a,d,f)
        self.data=[original]+[tuple(x.copy() for x in original) for _ in range(p.k-1)]
        self.counts=Counter(event_reads=len(root),field_reads=3*p.n+1,
                  routes=p.n,locals=p.n,outputs=p.n,copied_slots=sum(map(len,original))*(p.k-1))

    def step(self,b,key,event,ask):
        x,a,d,f=self.data[b]
        x[key]=event
        c=self.counts
        c['event_reads']+=1
        i,u=divmod(key,4)
        if i==self.n:
            for j in range(self.n):
                f[j]=invert(d[j],event)
            c['outputs']+=self.n
        else:
            if u<2:
                c['field_reads']+=1
                if x[4*i+2][0]!=u:
                    c['ignored_votes']+=1
                    return tuple(f[j] for j in ask)
            if u!=3:
                a[i]=source(x,{},i)
                c['routes']+=1
                c['field_reads']+=1+int(a[i][2]!=0)
            d[i]=invert(a[i],x[4*i+3])
            f[i]=invert(d[i],x[-1])
            c['field_reads']+=2
            c['locals']+=1
            c['outputs']+=1
        return tuple(f[j] for j in ask)

    def slots(self):
        return dict(source_slots=len(self.data[0][0])*len(self.data),
                    retained_nodes=3*self.n*len(self.data),peak_extra_slots=0)


class SharedDirect:
    """Read only the selected dynamic path from a shared immutable root + deltas."""
    def __init__(self,p):
        self.root=tuple(initial(p.prefix))
        self.deltas=[{} for _ in range(p.k)]
        self.counts=Counter(event_reads=len(self.root))

    def step(self,b,key,event,ask):
        delta=self.deltas[b]
        delta[key]=event
        c=self.counts
        c['event_reads']+=1
        global_=delta.get(len(self.root)-1) or self.root[-1]
        result=[]
        for i in ask:
            a=source(self.root,delta,i)
            local=delta.get(4*i+3) or self.root[4*i+3]
            result.append(invert(invert(a,local),global_))
        c['routes']+=len(result)
        c['locals']+=len(result)
        c['outputs']+=len(result)
        c['field_reads']+=1+2*len(result)+sum(a[2]!=0 for a in result)
        return tuple(result)

    def slots(self):
        return dict(source_slots=len(self.root)+sum(map(len,self.deltas)),
                    retained_nodes=0,peak_extra_slots=0)


class Memo:
    """Demand cache with path-sensitive invalidation and a lazy global version.

    A cached answer carries both its own guard stamp and an unambiguous local
    dependency stamp. Invalidations never enqueue unobserved outputs. A
    selector change always invalidates the route, even if both sources agree.
    """
    share=True
    reuse=False
    def __init__(self,p):
        self.n=p.n
        root=initial(p.prefix)
        if self.share:
            self.roots=[tuple(root)]*p.k
        else:
            self.roots=[root]+[root.copy() for _ in range(p.k-1)]
        self.deltas=[{} for _ in range(p.k)]
        self.caches=[{} for _ in range(p.k)]
        self.common={}
        self.counts=Counter(event_reads=len(root),copied_slots=0 if self.share else len(root)*(p.k-1))

    def step(self,b,key,event,ask):
        root,delta,cache=self.roots[b],self.deltas[b],self.caches[b]
        c=self.counts
        c['event_reads']+=1
        if self.share:
            delta[key]=event
        else:
            root[key]=event
        i,u=divmod(key,4)
        if i in cache:
            a,d,f=cache[i]
            if u==3:
                cache[i]=(a,None,None)
            elif u==2:
                del cache[i]
            else:
                c['field_reads']+=1
                chosen=(delta.get(4*i+2) or root[4*i+2])[0]
                if chosen==u:
                    del cache[i]
                else:
                    c['ignored_votes']+=1
        # Every query checks the global stamp. No scan on a global edit.
        common=delta.get(4*self.n) or root[-1]
        c['field_reads']+=1
        ret=[]
        for j in ask:
            a,d,f=cache.get(j,(None,None,None))
            if f is not None and f[-1]==common[1]:
                c['cache_hits']+=1
                ret.append(f)
                continue
            if self.reuse and a is None and 4*j+2 not in delta:
                # The selector must be inherited. An unselected source may
                # have changed without spoiling the inherited active path.
                route=root[4*j+2][0]
                c['field_reads']+=1
                if route is None or 4*j+route not in delta:
                    a,d0,f0=self.common.get(j,(None,None,None))
                    if a is None:
                        a=source(root,{},j)
                        c['routes']+=1
                        c['field_reads']+=1+int(a[2]!=0)
                    else:
                        c['root_route_hits']+=1
                    if 4*j+3 not in delta:
                        if d0 is None:
                            d0=invert(a,root[4*j+3])
                            c['locals']+=1
                            c['field_reads']+=1
                        else:
                            c['root_local_hits']+=1
                        d=d0
                        if 4*self.n not in delta:
                            if f0 is None:
                                f0=invert(d0,common)
                                c['outputs']+=1
                            else:
                                c['root_output_hits']+=1
                            f=f0
                    self.common[j]=(a,d0,f0)
                    if f is not None:
                        cache[j]=(a,d,f)
                        ret.append(f)
                        continue
            if a is None:
                a=source(root,delta,j)
                c['routes']+=1
                c['field_reads']+=1+int(a[2]!=0)
            if d is None:
                local=delta.get(4*j+3) or root[4*j+3]
                d=invert(a,local)
                c['locals']+=1
                c['field_reads']+=1
            f=invert(d,common)
            c['outputs']+=1
            cache[j]=(a,d,f)
            ret.append(f)
        return tuple(ret)

    def slots(self):
        return dict(source_slots=(len(self.roots[0]) if self.share else sum(map(len,self.roots)))+
                          sum(map(len,self.deltas)),
                    retained_nodes=sum(v is not None for d in [*self.caches,self.common] for a in d.values() for v in a),
                    peak_extra_slots=0)


class CopyMemo(Memo):
    """Same query and invalidation algorithm, independently mutable branch arrays."""
    share=False


class ProofMemo(Memo):
    """Additionally memoize only root paths whose active dependencies match."""
    reuse=True


ENGINES={"replay":Replay,"copy_eager":CopyEager,"copy_direct":CopyDirect,
         "copy_memo":CopyMemo,"shared_direct":SharedDirect,"shared_memo":Memo,
         "proof_memo":ProofMemo}


def errors(p,prediction,gold):
    counts=Counter()
    for (b,_,_,queries),observed,reference in zip(p.actions,prediction,gold,strict=True):
        assert len(queries)==len(observed)==len(reference)
        for x,y in zip(observed,reference):
            counts['queries']+=1
            counts['wrong_value']+=x[0]!=y[0]
            counts['wrong_chain']+=x[1:]!=y[1:]
            counts['value_ok_stale_chain']+=x[0]==y[0] and x[1:]!=y[1:]
            counts['sibling_ids']+=any(uid>len(p.prefix) and (uid-len(p.prefix)-1)%p.k!=b for uid in x[1:])
            counts['joint_errors']+=x!=y
            counts['unknown']+=y[0] is None
    return dict(counts)


def unsafe(p,gold):
    """Negative controls sharing a state or an answer key across live branches."""
    data=initial(p.prefix)
    shared,answer_only=[],[]
    remembered={}
    for (b,key,event,ask),refs in zip(p.actions,gold):
        data[key]=event
        shared.append(tuple(read_all(data,j) for j in ask))
        answer_only.append(tuple(remembered.setdefault(j,v) for j,v in zip(ask,refs)))
    return {"single_mutable_world":errors(p,shared,gold),"query_text_only":errors(p,answer_only,gold)}
