"""Post-primary experiment. A structural certificate-size lower bound.

This file is deliberately isolated from retain_text.py, which remains frozen.
Only text-derived expressions and their observed signs enter the method.
"""
from __future__ import annotations
from functools import lru_cache
from operator import or_
from functools import reduce
import retain_text as rt

@lru_cache(None)
def incompatible(a,b):
    """Sound but deliberately incomplete disjointness test."""
    if type(a) is tuple and type(b) is tuple and a[0]==b[0]:
        return incompatible(a[1],b[1]) and incompatible(a[2],b[2])
    if type(a) is not tuple and type(b) is not tuple:return a!=b
    return False

@lru_cache(None)
def lower(node):
    """Return a support superset and a *uniform* certificate-size bound."""
    if type(node) is not tuple:return 0,0
    i,a,b=node
    sa,la=lower(a)
    sb,lb=lower(b)
    bit=1<<i
    if bit&(sa|sb):
        raise ValueError("presumed read-once along every root-to-leaf path")
    first=1+min(la,lb)
    if incompatible(a,b):
        bound=first
    else:
        both=max(la,lb,la+lb-(sa&sb).bit_count())
        bound=min(first,both)
    return bit|sa|sb,bound

def prepare(q):
    return max(lower(x)[1] for x in q)

def cheapest(q,v,floor,compiled):
    path=rt.path(q,v)
    size=path.bit_count()
    if size<floor:raise AssertionError("invalid lower bound")
    if size==floor:return path,"bound",0,0
    # Only consider coordinates used by the observed path. Every influencing
    # coordinate must belong to this sufficient certificate. Stop at the first
    # coordinate for which no scalar output can exhibit a singleton witness.
    left=path
    checks=0
    by_path=[(x,*rt.evaluate(x,v)) for x in q]
    while left:
        bit=left&-left
        for expr,current,used in by_path:
            if not used&bit:continue
            checks+=1
            if rt.evaluate(expr,v^bit)[0]!=current:break
        else:
            sols=rt.symbolic(q,v,compiled)[0]
            return (path if size==sols[0].bit_count() else sols[0]),"fallback",checks,sum(len(compiled[x]) for x in q)
        left^=bit
    return path,"witness",checks,0
