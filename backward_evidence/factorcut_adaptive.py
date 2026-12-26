"""Exploratory cost-aware transition. Keep thin families as explicit cuts.

A cross product of at least two pairs can share rows; promote only when both
sides contain at least two sources. Once a computation reads a row block it
uses rows until that block disappears. Never converts a dense block to a set
during the fixed-point loop. Encoding changes alone must not trigger events.
"""
import temporal_logic as tl
import factorcut_logic as f

def rows(v):
    s,p=v
    if isinstance(p,f.Rows):return v
    if not p:return s,None
    result={}
    for a in p:
        i=a&-a
        result[i]=result.get(i,0)|(a^i)
    return s,f.Rows(result)

def sparse_join(source,states,body):
    if not body:return source,tl.EMPTY
    if len(body)==1:
        item=states[body[0]]
        if item is None:return None
        s,p=item
        if not p:return source|s,tl.EMPTY
        if isinstance(p,f.Rows):return f.product(source,states,body)
        if not any(v&source for v in p):return source|s,p
        return source|s,frozenset(v for v in p if not v&source)
    s=source
    p=tl.EMPTY
    dense=None
    for j in body:
        v=states[j]
        if v is None:return None
        x,cuts=v
        s|=x
        if not cuts:continue
        if isinstance(cuts,f.Rows):
            if dense is None:dense=[]
            dense.append(cuts)
        else:p=p|cuts
    if dense is not None:
        if p:dense.append(rows((0,p))[1])
        return f.combine(s,dense)
    if p:p=frozenset(v for v in p if not v&s)
    return s,p

def adaptive_meet(left,right):
    a,p=left
    b,q=right
    if not p and not q:
        s=a&b
        if s==a:return left
        if s==b:return right
        x,y=a^s,b^s
        if x&(x-1) and y&(y-1):
            d={}
            f.block(d,x,y)
            return s,f.Rows(d)
        if not x&(x-1) and not y&(y-1):
            return s,frozenset((x|y,))
        return s,frozenset(tl.cross(x,y))
    if isinstance(p,f.Rows) or isinstance(q,f.Rows) or ((a&~b).bit_count()>=2 and (b&~a).bit_count()>=2):
        return f.meet(rows(left),rows(right))
    if p is None:left=(a,tl.EMPTY)
    if q is None:right=(b,tl.EMPTY)
    return tl.meet(left,right)

def same(old,current):
    if old==current:return True
    if old[0]!=current[0]:return False
    if not old[1] or not current[1]:return not old[1] and not current[1]
    if type(old[1]) is type(current[1]):return False
    return rows(old)==rows(current)

class Adaptive:
    def __init__(self,g):self.a=[None]*g.m
    def apply(self,v,body,h):
        state=self.a
        result=sparse_join(v,state,body)
        if result is None:return False
        old=state[h]
        if old is not None:
            result=adaptive_meet(old,result)
            if same(old,result):return False
        state[h]=result
        return True
    def value(self,j):
        s,p=self.a[j]
        if p is None:return s,tl.EMPTY
        return self.a[j]

def normalize(v):
    s,p=v
    if isinstance(p,f.Rows):return f.normalized(v)
    return s,p or tl.EMPTY

def intervals(log,n):
    if not log:return None
    if not any(isinstance(v[1],f.Rows) for t,v in log):
        return tl.intervals(log,n)
    return f.intervals([(t,rows(v)) for t,v in log],n)

def solve(g,request=None):
    return [intervals(log,g.n) for log in tl.events(g,Adaptive(g),request=request)]
