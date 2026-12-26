"""Versioned, append-only source groups; paths reuse local source bit ordinals.

A concrete source is identified by (tree node id, offset in node chunk). Sources
from different branches may use the same local ordinal but can never be merged.
The durable event index stores tree-qualified changes. Branch recovery uses one
root-to-target path and strictly local source ordinal order.
"""
from __future__ import annotations
from collections import deque,Counter
from dataclasses import dataclass
from bisect import bisect_right
import temporal_logic as tl

@dataclass(frozen=True,slots=True)
class Node:
    parent:int
    depth:int
    start:int
    groups:tuple

@dataclass(frozen=True,slots=True)
class Tree:
    nodes:tuple
    children:tuple
    paths:tuple
    atoms:tuple
    @property
    def m(self):return len(self.atoms)

def make(chunks,atoms):
    # groups are raw lists of (body,head); group ownership is the source.
    nodes=[]
    paths=[]
    children=[[] for _ in chunks]
    for j,(parent,groups) in enumerate(chunks):
        assert (j==0 and parent==-1) or 0<=parent<j
        start=0 if j==0 else nodes[parent].start+len(nodes[parent].groups)
        edges=tuple(tuple((1<<(start+k),tuple(body),head) for body,head in group)
                       for k,group in enumerate(groups))
        node=Node(parent,0 if j==0 else nodes[parent].depth+1,start,edges)
        nodes.append(node)
        paths.append((j,) if not j else paths[parent]+(j,))
        if j:children[parent].append(j)
    return Tree(tuple(nodes),tuple(map(tuple,children)),tuple(paths),tuple(atoms))

def graph(tree,j):
    groups=tuple(group for node in tree.paths[j] for group in tree.nodes[node].groups)
    return tl.Graph(groups,tree.atoms,{},len(groups))

def source(tree,node,ordinal):
    """Resolve a zero-based ordinal to its unique owner on the selected path."""
    for owner in reversed(tree.paths[node]):
        z=tree.nodes[owner]
        if z.start<=ordinal<z.start+len(z.groups):
            return owner,ordinal-z.start
    raise IndexError("source absent on selected path")
def ordinal(tree,node,owner,offset):
    if owner not in tree.paths[node] or not 0<=offset<len(tree.nodes[owner].groups):
        raise KeyError("foreign branch or unknown source")
    return tree.nodes[owner].start+offset

def intervals(tree,index,node,atom):
    log=[]
    for owner in tree.paths[node]:
        z=index[owner].get(atom)
        if z:log.extend(z)
    leaf=tree.nodes[node]
    return tl.intervals(log,leaf.start+len(leaf.groups))

def lookup(tree,index,node,atom,refs):
    """Find when a named deletion would remove a proof in each prefix.

    For a pair, return both the interval as an inclusion-minimal pair and
    the loss interval of the two-source deletion itself (including singleton
    causes). Restrict evaluation to prefixes containing all named sources.
    """
    if not 1<=len(refs)<=2 or len(set(refs))!=len(refs):raise ValueError("one or two unique sources")
    slots=[ordinal(tree,node,*p) for p in refs]
    since=max(slots)+1
    mask=sum(1<<i for i in slots)
    end=tree.nodes[node].start+len(tree.nodes[node].groups)+1
    first=None
    prior=None
    begin=None
    until=None
    active_first=None
    active_last=None
    for owner in tree.paths[node]:
        for t,value in index[owner].get(atom,()):
            if first is None:first=t
            if prior is None:
                prior=t,value
                continue
            a,v=prior
            start=max(a,since)
            if start<t:
                loss=bool(v[0]&mask or mask in v[1])
                minimal=loss if len(refs)==1 else mask in v[1]
                if loss:
                    if active_first is None:active_first=start
                    active_last=t
                if minimal:
                    if begin is None:begin=start
                    until=t
            prior=t,value
    if prior is not None:
        a,v=prior
        start=max(a,since)
        loss=bool(v[0]&mask or mask in v[1])
        minimal=loss if len(refs)==1 else mask in v[1]
        if loss:
            if active_first is None:active_first=start
            active_last=end
        if minimal:
            if begin is None:begin=start
            until=end
    return (first,None if active_first is None else (active_first,active_last),
            None if begin is None else (begin,until))

def timeline(tree,index,goal,j):
    # Produce the public source-keyed intervals, including first proof / no proof.
    info=intervals(tree,index,j,goal)
    if info is None:return None
    first,s,p=info
    return (first,{source(tree,j,x.bit_length()-1):end for x,end in s.items()},
         {tuple(source(tree,j,a.bit_length()-1) for a in tl.bits(mask)):span for mask,span in p.items()})

def full(tree,index):
    return [{atom:intervals(tree,index,j,atom) for atom in
             set().union(*(index[q] for q in tree.paths[j]))} for j in range(len(tree.nodes))]

class State:
    """Shared immutable adjacency tuples. The copy control copies pointer arrays only."""
    __slots__=("a","uses","engine")
    def __init__(self,tree):
        self.engine=tl.Sparse(tree)
        self.a=self.engine.a
        self.uses=[()]*tree.m
    def copy(self):
        s=object.__new__(State)
        s.engine=object.__new__(tl.Sparse)
        s.a=s.engine.a=self.a.copy()
        s.uses=self.uses.copy()
        return s

def apply_chunk(state,node,stats=None,undo=None,record=True):
    """Settle each source before announcing an event. Only changed slots logged."""
    uses=state.uses
    algebra=state.engine
    apply=algebra.apply
    queue=deque()
    changes=set()
    delta={}
    before={}
    before_uses={}
    for t,group in enumerate(node.groups,node.start+1):
        for edge in group:
            bit,body,h=edge
            for a in body:
                if undo is not None and a not in before_uses:before_uses[a]=uses[a]
                uses[a]=uses[a]+(edge,)
            past=state.a[h]
            if stats is not None:stats["attempt"]+=1
            if apply(bit,body,h):
                if undo is not None and h not in before:before[h]=past
                queue.append(h)
                changes.add(h)
                if stats is not None:stats["change"]+=1
        while queue:
            for bit,body,h in uses[queue.popleft()]:
                past=state.a[h]
                if stats is not None:stats["attempt"]+=1
                if apply(bit,body,h):
                    if undo is not None and h not in before:before[h]=past
                    queue.append(h)
                    changes.add(h)
                    if stats is not None:stats["change"]+=1
        if record:
            for h in changes:delta.setdefault(h,[]).append((t,state.a[h]))
        if stats is not None:
            stats["sources"]+=1
            stats["events"]+=len(changes)
        changes.clear()
    if undo is not None:undo.append((before,before_uses))
    return delta

def build(tree,alg="rollback",stats=None,record=True,reverse=False):
    """Return compact branch-local events; any branch can be queried afterwards.

    Independent baseline replays each node's full ancestry. All branches,
    including internal versions, must be queryable. Shared engines copy or
    restore state at fork points only, preserving each permanent event block.
    """
    out=[None]*len(tree.nodes)
    def visit(j,state,active):
        for idx,k in enumerate(reversed(tree.children[j]) if reverse else tree.children[j]):
            restore=idx<len(tree.children[j])-1
            undo=[] if alg=="rollback" and restore else None
            nxt=state.copy() if alg=="copy" and restore else state
            if stats is not None and alg=="copy" and restore:stats["copy_slots"]+=2*tree.m
            out[k]=apply_chunk(nxt,tree.nodes[k],stats,undo,record)
            held=0
            if undo:
                held=len(undo[0][0])+len(undo[0][1])
                if stats is not None:stats["undo_slots"]+=held
            if stats is not None:
                live=active+held+(2*tree.m if alg=="copy" and restore else 0)
                stats["peak_extra_slots"]=max(stats["peak_extra_slots"],live)
            # A rollback protected only at this level must also enclose
            # descendants on its last child path. Record old values at every
            # node for that protected path, or state will leak on return.
            if alg=="rollback" and restore:
                descend_rollback(k,nxt,active+held,True)
            else:
                visit(k,nxt,active+held+(2*tree.m if alg=="copy" and restore else 0))
            if undo:
                for a,v in undo[0][0].items():state.a[a]=v
                for a,v in undo[0][1].items():state.uses[a]=v
    def descend_rollback(j,state,active,protect):
        for k in (reversed(tree.children[j]) if reverse else tree.children[j]):
            undo=[]
            out[k]=apply_chunk(state,tree.nodes[k],stats,undo,record)
            held=len(undo[0][0])+len(undo[0][1])
            if stats is not None:
                stats["undo_slots"]+=held
                stats["peak_extra_slots"]=max(stats["peak_extra_slots"],active+held)
            descend_rollback(k,state,active+held,True)
            for a,v in undo[0][0].items():state.a[a]=v
            for a,v in undo[0][1].items():state.uses[a]=v
    if alg=="independent":
        for j,path in enumerate(tree.paths):
            state=State(tree)
            for owner in path:
                out[j]=apply_chunk(state,tree.nodes[owner],stats,None,record and owner==j)
        return out
    if alg not in ("copy","rollback","unsafe"):raise KeyError(alg)
    root=State(tree)
    out[0]=apply_chunk(root,tree.nodes[0],stats,None,record)
    visit(0,root,0)
    return out
