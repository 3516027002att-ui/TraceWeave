"""EV2 pool / EV3 contiguous-prefix controls; disjoint from scoring metadata."""
from hashlib import sha256
from natbudget_wire import LETTERS,indices,header,line,queryline,make,decode
from natbudget_select import within,exact,canonical,individual,greedy,candidates
from natrewrite_logic import Graph,split,query,outcome,bm25
from natbudget_wire import Cost


def support_union(plan):
    union=0
    for m in plan:
        union|=m
    return union


def pool_exact(options,cost,cap):
    """No per-request references. A selected raw source need only be paid once.
    A state is a union of full candidate supports. Every affordable plan has
    an equivalent such union after discarding sources used by no selected proof.
    """
    states={0}
    for choices in options:
        fresh=set(states)
        for old in states:
            for m in choices:
                union=old|m
                if within(*cost.evidence(union),cap):
                    fresh.add(union)
        states=fresh
    def key(mask):
        count=sum(any(m&mask==m for m in choices) for choices in options)
        return -count,*cost.evidence(mask),mask
    return min(states,key=key)


def pool_lexical(ranks,cost,cap):
    union=0
    for r in range(len(ranks[0])):
        for ranking in ranks:
            trial=union|(1<<ranking[r])
            if within(*cost.evidence(trial),cap):
                union=trial
    return union


def emit_pool(text,parts,qs,mask):
    packet=make(text,parts,qs,(0,)*len(qs))
    h,queryrows=packet.split('\n',1)
    return 'EV2'+h[3:]+'\n'+''.join(line(parts[i],i) for i in indices(mask))+queryrows


def emit_contiguous(text,qs,substring):
    return ('EV3'+header(text)[3:]+('T '+substring+'\n' if substring else '')+
            ''.join(queryline(i,q,0) for i,q in enumerate(qs)))


def measure(packet,tk):
    return len(tk.encode(packet,add_special_tokens=False).ids),len(packet.encode('utf8'))


def prefix(text,parts,qs,tk,cap,bounded=True):
    # No fragment index needed to locate a literal prefix. Include the T tag.
    if not bounded:
        return emit_contiguous(text,qs,text)
    for p in reversed(parts):
        s=text[:p.span[1]]
        r='T '+s+'\n'
        if len(r.encode('utf8'))<=cap[1] and len(tk.encode(r,add_special_tokens=False).ids)<=cap[0]:
            return emit_contiguous(text,qs,s)
    return emit_contiguous(text,qs,'')


def encode(text,qs,tk,model,mode,cap):
    """All input parsing, all costs needed by this encoder, bytes & final tokenization."""
    if mode=='full':
        packet=emit_contiguous(text,qs,text)
    else:
        parts=split(text)
        if mode=='prefix':
            packet=prefix(text,parts,qs,tk,cap)
        else:
            cost=Cost(text,parts,qs,tk)
            items=tuple(map(query,qs))
            if mode=='pool_bm25':
                mask=pool_lexical([bm25(parts,q) for q in items],cost,cap)
                packet=emit_pool(text,parts,qs,mask)
            else:
                options=candidates(Graph(parts,model),items)
                if mode=='pool':
                    packet=emit_pool(text,parts,qs,pool_exact(options,cost,cap))
                elif mode=='mapped':
                    packet=make(text,parts,qs,exact(options,cost,cap)[0])
                elif mode=='independent':
                    packet=make(text,parts,qs,individual(canonical(options,cost),cost,cap),True)
                else:
                    raise ValueError(mode)
    wire=packet.encode('utf8')
    return wire,len(tk.encode(packet,add_special_tokens=False).ids)


def unpack(wire):
    packet=wire.decode('utf8')
    kind=packet[:3]
    assert kind in ('EV1','EV2','EV3')
    if kind=='EV3':
        top,rest=packet.split('\n',1)
        literal=''
        if rest.startswith('T '):
            literal,rest=rest.split('\n',1)
            literal=literal[2:]
        digest,_,qs,refs=decode('EV1'+top[3:]+'\n'+rest)
        assert not any(refs)
        return kind,digest,{},qs,refs,literal
    digest,sources,qs,refs=decode('EV1'+packet[3:])
    if kind=='EV2':
        assert not any(refs)
    return kind,digest,{LETTERS.index(k):v for k,v in sources.items()},qs,refs,None


def receive(wire,model,share=True):
    """Only the received UTF8 wire bytes and fixed parser. Return the actual
    source IDs traversed by each freshly found proof, not the candidate union.
    """
    kind,_,sources,qs,refs,literal=unpack(wire)
    if literal is not None:
        parts=split(literal)
        common=tuple(range(len(parts)))
    else:
        common=tuple(sorted(sources))
    cache={}
    out=[]
    for q,ref in zip(qs,refs):
        key=ref if kind=='EV1' else common
        if not key:
            out.append(('Unknown',()))
            continue
        if not share or key not in cache:
            if literal is None:
                parts=split(' '.join(sources[i][2] for i in key))
            assert len(parts)==len(key)
            cache[key]=Graph(parts,model)
        graph=cache[key]
        item=query(q)
        proof=graph.prove(item,'routed')
        out.append((outcome(item,proof),tuple(key[i] for i in proof[1]) if proof else ()))
    return tuple(out)


def verify(wire,tokens,tk,text,qs,parts):
    packet=wire.decode('utf8')
    ids=tk.encode(packet,add_special_tokens=False).ids
    assert len(ids)==tokens and tk.decode(ids,skip_special_tokens=False)==packet
    kind,digest,sources,observed,refs,literal=unpack(wire)
    assert digest==sha256(text.encode('utf8')).hexdigest() and tuple(observed)==tuple(qs)
    if literal is not None:
        assert text.startswith(literal)
        assert split(literal)==parts[:len(split(literal))]
        return (1<<len(split(literal)))-1
    for i,(a,b,s) in sources.items():
        assert parts[i].span==(a,b) and text[a:b]==s
    return sum(1<<i for i in sources)

