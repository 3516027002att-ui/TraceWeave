"""Exact loss separation via closed sets, for the 'compatible' contract.
Requires one independent bit per editable source position (shared by groundings).
No learned weights, tokenizers or data. Only positive Horn over signed atoms.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from robust_logic import cover,lowbits

def components(universe,edges):
    """Iterative Kosaraju over single-bit signed-atom IDs."""
    forward={a:set() for a in lowbits(universe)}
    reverse={a:set() for a in forward}
    for body,h in edges:
        if not h&universe:continue
        for a in lowbits(body&universe):
            forward[a].add(h)
            reverse[h].add(a)
    seen=0
    order=[]
    for root in forward:
        if seen&root:continue
        stack=[root]
        while stack:
            u=stack.pop()
            if u<0:order.append(-u)
            elif not seen&u:
                seen|=u
                stack.append(-u)
                stack.extend(forward[u])
    seen=0
    for root in reversed(order):
        if root&seen:continue
        stack=[root]
        group=0
        while stack:
            u=stack.pop()
            if not seen&u:
                seen|=u
                group|=u
                stack.extend(reverse[u])
        yield group

def masks(m):
    x=0
    while True:
        yield x
        x=(x-m)&m
        if not x:break

def close(rules,t):
    while True:
        old=t
        for b,h in rules:
            if b&t==b:t|=h
        if old==t:return t

def active(parts,h,i,x):
    body=0
    for a,j in parts:body|=1<<(a^int(j>=0 and x>>j&1))
    return body,1<<(h^int(i>=0 and x>>i&1))

def minimal(values):
    out=[]
    for x in sorted(set(values),key=lambda z:(z.bit_count(),z)):
        if all(v&x!=v for v in out):out.append(x)
    return tuple(out)

class Compatible:
    def __init__(self,p):
        self.n=p.n
        self.rows=[]
        self.stats=Counter()
        self.even=sum(1<<i for i in range(0,len(p.names),2))
        for parts,a,i,group in list(p.rules)+[((),a,i,g) for a,i,g in p.facts]:
            self.rows.append((parts,a,i,sum(1<<j for j in group)))
        self.orig=[active(z,h,i,0) for z,h,i,_ in self.rows]
        self.memo={}
        self.gains={}
        self.old={}
        for parts,h,i,g in self.rows:
            if not g:continue
            for x in masks(g):
                b,y=active(parts,h,i,x)
                f=self.reference(b)
                if f&(f>>1)&self.even:continue
                if x==0:self.old[b]=self.old.get(b,0)|g
                elif not f&y:self.gains.setdefault(x,b)
        self.gains={x:self.gains[x] for x in minimal(self.gains)}

    def reference(self,b):
        if b not in self.memo:self.memo[b]=close(self.orig,b)
        return self.memo[b]

    def separate(self,k):
        """Return (free edit mask, future facts) witnessing failure, or None."""
        for x,b in self.gains.items():
            if not k&x:return x,b
        fixed=[]
        free=defaultdict(list)
        for row,edge in zip(self.rows,self.orig):
            g=row[3]&~k
            if not g:fixed.append(edge)
            else:free[g].append(row[:3])
        seen=set()
        for b,g in self.old.items():
            if not g&~k:continue
            f=self.reference(b)
            c=close(fixed,b)
            # Every allowed variant contains the fixed program. Equal fixed
            # closures therefore imply equal closures under every variant.
            if c in seen:
                self.stats['merged_contexts']+=1
                continue
            seen.add(c)
            self.stats['tested']+=1
            if c==f:
                self.stats['fixed_exact']+=1
                continue
            x=self.loss(fixed,free,c,f)
            if x is not None:
                assert x and not k&x
                return x,b

    def loss(self,fixed,free,c,f):
        """Consistent f and all gains covered. No local cube for loss.
        A live binding determines at most one assignment to free premises.
        """
        groups=[]
        dead=0
        stats=self.stats
        stats['unresolved']+=1
        for mask,rows in free.items():
            bucket=defaultdict(list)
            for parts,h,i in rows:
                stats['binding_checks']+=1
                x=body=0
                for a,j in parts:
                    if f>>a&1:body|=1<<a
                    elif j>=0 and mask>>j&1 and f>>(a^1)&1:
                        body|=1<<(a^1)
                        x|=1<<j
                    else:break
                else:
                    # If a free head could fire at f then a sign not in f
                    # would be an uncovered gain. A stable head in c adds nothing.
                    assert (i<0 or not mask>>i&1) and f>>h&1
                    if not c>>h&1:bucket[x].append((body,1<<h))
            if len(bucket)<1<<mask.bit_count():
                # Ascending subset order takes <= len(bucket)+1 steps.
                dead|=next(x for x in masks(mask) if x not in bucket)
                stats['disabled_sources']+=1
                stats['omitted_source_settings']+=1<<mask.bit_count()
            else:
                groups.append(bucket)
                stats['retained_sources']+=1

        @lru_cache(None)
        def search(t):
            stats['states']+=1
            if t==f:return None
            best=None
            witness=dead
            for bucket in groups:
                options=[]
                for x,variants in bucket.items():
                    d=0
                    for body,y in variants:
                        if body&t==body:d|=y&~t
                    if not d:
                        witness|=x
                        break
                    options.append(d)
                else:
                    # Every closed extension contains T plus one whole set D,
                    # hence also one of the inclusion-minimal D sets.
                    frontier=minimal(options)
                    if best is None or len(frontier)<len(best):best=frontier
                    if len(best)==1:break
            if best is None:
                stats['proper_closed']+=1
                return witness
            stats['branch_states']+=int(len(best)>1)
            stats['forced_states']+=int(len(best)==1)
            for d in best:
                candidate=search(close(fixed,t|d))
                if candidate is not None:return candidate
            return None
        if not groups:
            stats['all_disabled']+=1
            return dead
        active_edges=[(b,h) for b,h in fixed if b&f==b]
        # A source that we can disable may be omitted from the graph.
        # Replacing it by its disabled choice only decreases a bad closure.
        for bucket in groups:
            for edges in bucket.values():active_edges.extend(edges)
        result=None
        for u in components(f&~c,active_edges):
            stats['components']+=1
            stats['max_component']=max(stats['max_component'],u.bit_count())
            start=close(fixed,f^u)
            result=search(start)
            if result is not None:break
        stats['safe_despite_gap']+=int(result is None)
        search.cache_clear()
        return result

    def minimum(self):
        cuts=self.gains.copy()
        while True:
            k,_=cover(minimal(cuts))
            bad=self.separate(k)
            if bad is None:return k,cuts
            x,b=bad
            assert x not in cuts
            cuts[x]=b
