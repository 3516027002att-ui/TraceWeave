"""Read batches of prefix queries against an append-only controlled document.

Only three inputs: text up to the last visible period, (ordinal, question) pairs
and output level.  No dataset metadata or ground truth enter this module.
All positions are 0-based source character intervals. No absolute token rank.
"""
from __future__ import annotations
from collections import defaultdict
from struct import pack
from time import perf_counter_ns as ns
import re
from proofext_logic import VARS, parse_sentence, dual
from temporal_logic import meet, EMPTY, bits

# In this grammar the final lexical item is the last word of the object
# (binary predicate) or the property (unary predicate), including negatives.
# A leading space belongs to the new sentence for the pinned pre-tokenizer.
LEVELS=('answer','proof','history')
METHODS=('private','versions','eager','shared','cone','words','cached','word_full','cold')

def spans(text):
    # Offsets are known from the raw stream delimiter. No word annotations.
    out=[]
    start=0
    while start<len(text):
        end=text.find('.', start)+1
        if end<=start or (start and text[start]!=' '):raise ValueError(text[start:])
        out.append((start,end))
        start=end
    return out

def read(text,s):
    x,y=s
    body,head=parse_sentence(text[x+int(x>0):y])
    if len(body)>2:raise ValueError(body)
    return body,head

def project(text,ss,requests,select):
    """Reverse-reachable end words, with deadlines propagated in decreasing order.
    A rule can apply after its own insertion: use the reader's time, not its ID.
    Return a subset of parsed sentences with original ordinals.
    """
    if not select:
        return [(i,*read(text,s)) for i,s in enumerate(ss,1)]
    index=defaultdict(list)
    for i,(_,hi) in enumerate(ss,1):
        j=text.rfind(' ',0,hi-1)+1
        index[text[j:hi-1]].append(i)
    found={}
    for t,a in sorted(requests,key=lambda z:-z[0]):
        stack=[a[2].rsplit(' ',1)[-1]]
        while stack:
            producers=index.pop(stack.pop(), ())
            for k in producers:
                if k>t:break
                body,h=read(text,ss[k-1])
                found[k]=(k,body,h)
                stack.extend(v[2].rsplit(' ',1)[-1] for v in body)
    return [found[k] for k in sorted(found)]

def bind(a,x):
    return (x,*a[1:]) if a[0] in VARS else a

def fast(rows,proof,counts=None):
    """Seminaive first arrivals and one deterministic derivation, without ground domain.
    Nodes received in the current round become triggers once. Only a proven
    first antecedent spawns a binding. No watches after a proof is complete.
    """
    fixed,generic,known,wait=defaultdict(list),defaultdict(list),defaultdict(list),defaultdict(list)
    arrival={}
    parents={}
    queue=[]
    checks=bindings=0
    def emit(key,x,y,h):
        if h not in arrival:
            arrival[h]=t
            if proof:parents[h]=(key,(x,y) if y else (x,) if x else ())
            queue.append(h)
    def fire(x,key,other,target):
        nonlocal bindings
        bindings+=1
        h=bind(target,x[0])
        if h in arrival:return
        y=bind(other,x[0]) if other else None
        if y and y not in arrival:
            wait[y].append((key,x,h))
        else:
            emit(key,x,y,h)
    for t,body,h in rows:
        if not body:
            emit(t,None,None,h)
        else:
            first=body[0]
            other=body[1] if len(body)>1 else None
            if other and other[0] in VARS and first[0] not in VARS:
                first,other=other,first
            rule=(t,other,h)
            if first[0] in VARS:
                generic[first[1:]].append(rule)
                for x in known.get(first[1:],()):fire(x,*rule)
            else:
                fixed[first].append(rule)
                if first in arrival:fire(first,*rule)
        for x in queue:
            known[x[1:]].append(x)
            for key,z,goal in wait.pop(x,()):
                checks+=1
                emit(key,z,x,goal)
            for rule in fixed.get(x,()):fire(x,*rule)
            for rule in generic.get(x[1:],()):fire(x,*rule)
        queue.clear()
    if counts is not None:
        counts.update(bindings=bindings,guard_releases=checks,proved_atoms=len(arrival))
    return arrival,parents

def detect(rows,wanted,counts=None):
    """Two-order deletion provenance. Subscribe only proven first antecedents.
    On a change, only already-fired producers using the changed premise need
    re-evaluation. All instances of a rule share the sentence bit. Log only
    consumer atoms and their last requested time, once per settled ordinal.
    """
    fixed,generic,known,wait=defaultdict(list),defaultdict(list),defaultdict(list),defaultdict(list)
    uses=defaultdict(list)
    changes=defaultdict(list)
    state={}
    queue=[]
    dirty=set()
    attempted=bindings=updates=arcs=0
    def apply(key,x,y,h):
        nonlocal attempted,updates
        attempted+=1
        s=key
        p=EMPTY
        if x:
            a,b=state[x]
            s|=a
            p=b
        if y:
            a,b=state[y]
            s|=a
            if b:p=p|b
        if p:p=frozenset(v for v in p if not v&s)
        old=state.get(h)
        nxt=(s,p) if old is None else meet(old,(s,p))
        if nxt!=old:
            updates+=1
            state[h]=nxt
            queue.append((h,old is None))
            if t<=wanted.get(h,0):dirty.add(h)
    def activate(key,x,y,h):
        nonlocal arcs
        edge=(key,x,y,h)
        uses[x].append(edge)
        arcs+=1
        if y and x!=y:uses[y].append(edge)
        apply(*edge)
    def fire(x,key,other,target):
        nonlocal bindings
        bindings+=1
        h=bind(target,x[0])
        y=bind(other,x[0]) if other else None
        if y and y not in state:
            wait[y].append((key,x,h))
        else:
            activate(key,x,y,h)
    for t,body,h in rows:
        bit=1<<(t-1)
        if not body:
            apply(bit,None,None,h)
        else:
            first=body[0]
            other=body[1] if len(body)>1 else None
            if other and other[0] in VARS and first[0] not in VARS:
                first,other=other,first
            rule=(bit,other,h)
            if first[0] in VARS:
                generic[first[1:]].append(rule)
                for x in known.get(first[1:],()):fire(x,*rule)
            else:
                fixed[first].append(rule)
                if first in state:fire(first,*rule)
        for x,new in queue:
            if new:
                known[x[1:]].append(x)
                for key,z,goal in wait.pop(x,()):activate(key,z,x,goal)
                for rule in fixed.get(x,()):fire(x,*rule)
                for rule in generic.get(x[1:],()):fire(x,*rule)
            else:
                for rule in uses.get(x,()):apply(*rule)
        queue.clear()
        for x in dirty:changes[x].append((t,state[x]))
        dirty.clear()
    if counts is not None:
        counts.update(bindings=bindings,attempts=attempted,ground_fired=arcs,
                      changed=updates,logged=sum(map(len,changes.values())),proved_atoms=len(state))
    return changes

def hist(log,limit):
    """All singleton and inclusion-minimal pair intervals through limit inclusive."""
    singles={}
    pairs={}
    active=0
    prev=EMPTY
    first=0
    for t,(s,p) in log:
        if t>limit:break
        if not first:first=t
        for b in bits(active & ~s):singles[b.bit_length()]=t
        for pair in prev-p:
            u,_=pairs[pair]
            pairs[pair]=(u,t)
        for pair in p-prev:pairs[pair]=(t,limit+1)
        active=s
        prev=p
    if not first:return ()
    for b in bits(active):singles[b.bit_length()]=limit+1
    P=tuple(sorted(((v&-v).bit_length(),v.bit_length(),a,b) for v,(a,b) in pairs.items()))
    return (first,tuple(sorted(singles.items())),P)

def solve(rows,requests,level,c=None):
    """Canonical output by polarity. Each proof node gives its literal,
    source ordinal and actual antecedent literals; every derivation is replayable.
    """
    if level=='history':
        wanted={}
        for t,a in requests:
            for x in (a,dual(a)):wanted[x]=max(t,wanted.get(x,0))
        logs=detect(rows,wanted,c)
    else:
        arrival,parents=fast(rows,level=='proof',c)
    cache={}
    def one(t,a):
        k=t,a
        if k in cache:return cache[k]
        selected=set()
        if level=='history':
            z=hist(logs.get(a,()),t)
            if z:
                selected.update(i for i,_ in z[1])
                for i,j,u,v in z[2]:
                    selected.add(i)
                    selected.add(j)
        elif a not in arrival or arrival[a]>t:
            z=()
        elif level=='answer':
            z=(1,)
        else:
            seen=set()
            stack=[a]
            while stack:
                x=stack.pop()
                if x in seen:continue
                seen.add(x)
                s,b=parents[x]
                selected.add(s)
                stack.extend(b)
            z=(arrival[a],tuple((x,*parents[x]) for x in sorted(seen)))
        cache[k]=(z,selected)
        return z,selected
    answers=[]
    for t,a in requests:
        pos,p=one(t,a)
        neg,n=one(t,dual(a))
        answers.append(((pos,neg),tuple(sorted(p|n))))
    if c is not None:c.update(signed_slots=len(cache))
    return answers

# Pinned pre-tokenizer on accepted controlled ASCII: each piece is ' '? + word
# or a single ','/'.'. No arbitrary strings or hidden-state memoization.
PIECES=re.compile(r' ?[a-zA-Z]+|[,.]')
VALID=re.compile(r'[A-Za-z]+(?:,? [A-Za-z]+)*\.(?: [A-Za-z]+(?:,? [A-Za-z]+)*\.)*')
class Native:
    def __init__(self,tk,c=None,word_cache=None):
        self.tk=tk
        self.c=c
        self.memo=word_cache
    def encode(self,text):
        enc=self.tk.encode(text,add_special_tokens=False)
        z=tuple((i,l,h) for i,(l,h) in zip(enc.ids,enc.offsets))
        if self.c is not None:self.c.update(encoded=len(z),calls=1,encoded_chars=len(text))
        return z
    def words(self,text,off):
        out=[]
        for m in PIECES.finditer(text):
            key=m[0]
            seq=self.memo.get(key)
            if seq is None:
                seq=self.encode(key)
                if len(self.memo)>=4096:self.memo.clear()
                self.memo[key]=seq
            elif self.c is not None:self.c.update(word_hits=1)
            a=off+m.start()
            out.extend((i,a+x,a+y) for i,x,y in seq)
        return tuple(out)
    def run(self,text,ss,selection,mode):
        if not selection:return {}
        if self.c is not None:self.c.update(selected=len(selection))
        if mode=='eager' or not VALID.fullmatch(text):
            if mode!='eager' and self.c is not None:self.c.update(fallback=1)
            z=self.encode(text)
            out=defaultdict(list)
            k=1
            for i,x,y in z:
                while x>=ss[k-1][1]:k+=1
                if x<ss[k-1][0] or y>ss[k-1][1]:
                    raise ValueError('token crosses unsupported source boundary')
                if k in selection:out[k].append((i,x,y))
            return {k:tuple(v) for k,v in out.items()}
        out={}
        for k in sorted(selection):
            x,y=ss[k-1]
            if mode in ('words','word_full','cold'):
                out[k]=self.words(text[x:y],x)
            elif mode=='cached':
                key=text[x:y]
                z=self.memo.get(key)
                if z is None:
                    z=self.encode(key)
                    if len(self.memo)>=4096:self.memo.clear()
                    self.memo[key]=z
                elif self.c is not None:self.c.update(sentence_hits=1)
                out[k]=tuple((i,a+x,b+x) for i,a,b in z)
            else:
                out[k]=tuple((i,a+x,b+x) for i,a,b in self.encode(text[x:y]))
        return out

def consume(answers,records,c=None):
    """Serialize identical explicit bytes to each consumer. No result pointers."""
    outputs=[]
    blocks={}
    for z,selection in answers:
        parts=[repr(z).encode('ascii'),b'\n',pack('<I',len(selection))]
        for k in selection:
            if k not in blocks:
                row=records[k]
                blocks[k]=pack('<II',k,len(row))+b''.join(pack('<III',*x) for x in row)
            parts.append(blocks[k])
            if c is not None:c.update(sent_out=1,ids_out=len(records[k]))
        value=b''.join(parts)
        outputs.append(value)
        if c is not None:c.update(bytes_out=len(value),proved=int(any(z)))
    return outputs

def batch(text,queries,level,method,tk,c=None,word_cache=None,detail=False):
    """The request contains an ordinal and raw question. All six policies
    receive the same text. private simulates readers who have no shared state.
    versions shares input parsing and stores one result per distinct version.
    Other policies use one timeline. Eager only tokenizes if some ID is needed.
    """
    assert method in METHODS and level in LEVELS
    if method=='private':
        out=[]
        if detail:all_details=[]
        for t,q in queries:
            # Input stream delimiter metadata (cut offsets) is available to all
            # clients. Slicing the visible prefix is charged to this baseline.
            end=0
            for _ in range(t):end=text.index('.',end)+1
            ans=batch(text[:end],[(t,q)],level,'shared',tk,c,None,detail)
            if detail:
                out.extend(ans[0])
                all_details.extend(ans[1])
            else:out.extend(ans)
        return (out,all_details) if detail else out
    if c is not None:start=ns()
    ss=spans(text)
    requests=[(t,parse_sentence(q)[1]) for t,q in queries]
    assert max(t for t,a in requests)==len(ss)
    rows=project(text,ss,requests,method in ('cone','words','cold'))
    if c is not None:
        now=ns()
        c.update(parse_ns=now-start,inputs=len(ss),input_chars=len(text),parsed=len(rows),batches=1,
                 requests=len(queries),parsed_chars=sum(ss[k-1][1]-ss[k-1][0] for k,b,h in rows))
        start=now
    if method=='versions':
        by_t=defaultdict(list)
        for i,(t,a) in enumerate(requests):by_t[t].append(i)
        answers=[None]*len(requests)
        for t,idx in by_t.items():
            v=solve(rows[:t],[requests[i] for i in idx],level,c)
            for i,z in zip(idx,v):answers[i]=z
        if c is not None:c.update(sweeps=len(by_t),visited=sum(by_t))
    else:
        answers=solve(rows,requests,level,c)
        if c is not None:c.update(sweeps=1,visited=len(rows))
    if c is not None:
        now=ns()
        c.update(logic_ns=now-start)
        start=now
    sel={k for _,selection in answers for k in selection}
    if method=='cold' or word_cache is None:word_cache={}
    rec=Native(tk,c,word_cache).run(text,ss,sel,method)
    if c is not None:
        now=ns()
        c.update(native_ns=now-start)
        start=now
    out=consume(answers,rec,c)
    if c is not None:c.update(serialize_ns=ns()-start)
    if detail:return out,[(z,{k:rec[k] for k in s}) for z,s in answers]
    return out
