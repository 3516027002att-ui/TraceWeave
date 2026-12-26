"""Candidate antichains and exact/greedy coverage on raw source masks."""
from collections import defaultdict,Counter
from natbudget_wire import indices


def minimal(masks):
    kept=[]
    for m in sorted(set(masks),key=lambda z:(z.bit_count(),z)):
        if not any(m&v==v for v in kept):
            kept.append(m)
    return tuple(kept)


def proof_sets(graph,person):
    """Every minimal proof support over the inferred graph, no hints from gold."""
    known=defaultdict(tuple)
    for j in graph.facts.get(person,()):
        mask=sum(1<<i for i in graph.groups[j])
        for w in graph.units[j][2]:
            known[w]=minimal((*known[w],mask))
    while True:
        moved=False
        for j in graph.rules:
            _,head,body=graph.units[j]
            masks=(sum(1<<i for i in graph.groups[j]),)
            for word in sorted(body):
                masks=minimal(x|y for x in masks for y in known[word])
                if not masks:
                    break
            new=minimal((*known[head],*masks))
            if new!=known[head]:
                known[head]=new
                moved=True
        if not moved:
            return dict(known)


def candidates(graph,queries):
    cache={}
    out=[]
    for q in queries:
        if q is None:
            out.append(())
            continue
        person,word,_=q
        if person not in cache:
            cache[person]=proof_sets(graph,person)
        out.append(cache[person].get(word,()))
    return tuple(out)


def within(a,b,cap):
    return a<=cap[0] and b<=cap[1]


def canonical(options,cost):
    return tuple((min(choices,key=lambda z:(*cost.packed(z,z.bit_count()),z)),) if choices else ()
                 for choices in options)


def individual(options,cost,cap,refill=False):
    """Local cheapest proofs in standalone-size order. Dedup may allow refill."""
    order=sorted(((*cost.packed(v[0],v[0].bit_count()),i,v[0]) for i,v in enumerate(options) if v))
    used_a=used_b=union=links=0
    plan=[0]*len(options)
    for a,b,i,m in order:
        x,y=cost.packed(union|m,links+m.bit_count()) if refill else (used_a+a,used_b+b)
        if within(x,y,cap):
            plan[i]=m
            used_a,used_b,union,links=x,y,union|m,links+m.bit_count()
    return tuple(plan)


def greedy(options,cost,cap):
    """Add the fitting proof with smallest dominant incremental resource fraction."""
    plan=[0]*len(options)
    union=links=0
    while True:
        best=None
        for i,choices in enumerate(options):
            if plan[i]:
                continue
            for m in choices:
                x,y=cost.packed(union|m,links+m.bit_count())
                if not within(x,y,cap):
                    continue
                p,q=cost.packed(m&~union,m.bit_count())
                key=(max(p*cap[1],q*cap[0]),x,y,i,m)
                if best is None or key<best:
                    best=key
        if best is None:
            return tuple(plan)
        _,_,_,i,m=best
        union|=m
        links+=m.bit_count()
        plan[i]=m


def exact(options,cost,cap):
    """DP state (union of billed sources, delivered count), value fewest
    mapping links and a witness. Dominance is exact since one link always
    costs one native ID and two bytes. Choices for future queries are independent.
    """
    table={(0,0):(0,())}
    transitions=0
    peak=1
    for choices in options:
        fresh={}
        for (union,n),(links,plan) in table.items():
            for m in (0,*choices):
                transitions+=1
                total=links+m.bit_count()
                mask=union|m
                u,v=cost.packed(mask,total)
                if not within(u,v,cap):
                    continue
                state=(mask,n+int(m!=0))
                entry=total,plan+(m,)
                if state not in fresh or entry<fresh[state]:
                    fresh[state]=entry
        table=fresh
        peak=max(peak,len(table))
    def criterion(row):
        (union,n),(links,plan)=row
        return (-n,*cost.packed(union,links),plan)
    (_,n),(_,plan)=min(table.items(),key=criterion)
    return plan,peak,transitions


def roundrobin(ranks,cost,cap):
    """Equal turns in original request order. Skip non-fitting fragments.
    Reusing an already sent segment still costs a query-to-segment link.
    """
    masks=[0]*len(ranks)
    union=links=0
    for r in range(len(ranks[0])):
        for i,rank in enumerate(ranks):
            m=1<<rank[r]
            x,y=cost.packed(union|m,links+1)
            if within(x,y,cap):
                union|=m
                links+=1
                masks[i]|=m
    return tuple(masks)

