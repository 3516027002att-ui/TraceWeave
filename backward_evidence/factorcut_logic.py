"""Canonical upper-triangular bit rows for exact deletion certificates of order <=2.

An integer key is one-hot (1 << lower source index); values are bitsets of
strictly larger source indexes. Rows are immutable by ownership after creation.
Each record is (singleton_bitset, rows_or_None); a missing atom is None.
No underlying temporal code is patched.
"""
from __future__ import annotations
import temporal_logic as tl

class Rows:
    __slots__=("rows","support","size")
    def __init__(self,rows):
        self.rows=rows
        support=size=0
        for i,js in rows.items():
            support |= i|js
            size+=js.bit_count()
        self.size=size
        self.support=support
    def __eq__(self,other):
        return self is other or (isinstance(other,Rows) and self.size==other.size and self.rows==other.rows)
    def first(self):
        i=next(iter(self.rows))
        j=self.rows[i]
        return i|(j&-j)
    def has(self,pair):
        i=pair&-pair
        return bool(self.rows.get(i,0)&(pair^i))

def freeze(data):
    return Rows(data) if data else None

def difference(p,q):
    if p is None or p is q:return
    if q is None:
        for i,js in p.rows.items():
            while js:
                j=js&-js
                yield i|j
                js-=j
    else:
        for i,js in p.rows.items():
            js &= ~q.rows.get(i,0)
            while js:
                j=js&-js
                yield i|j
                js-=j

def combine(s,rows):
    if not rows:return s,None
    if len(rows)==1 and not rows[0].support&s:return s,rows[0]
    u={}
    for row in rows:
        for i,js in row.rows.items():
            if i&s:continue
            js &= ~s
            if js:u[i]=u.get(i,0)|js
    return s,freeze(u)

def product(source,states,body):
    if not body:return source,None
    if len(body)==1:
        entry=states[body[0]]
        if entry is None:return None
        t,row=entry
        s=source|t
        if row is None or not row.support&s:return s,row
        return combine(s,[row])
    s=source
    rows=[]
    for pos in body:
        value=states[pos]
        if value is None:return None
        s|=value[0]
        if value[1] is not None:rows.append(value[1])
    return combine(s,rows)

def block(dest,left,right):
    # Disjoint bitsets. Sort each unordered pair once; no cell-by-cell loop.
    if not left or not right:return
    while left and right:
        bit=(left|right)&-(left|right)
        if bit&left:
            dest[bit]=dest.get(bit,0)|right
            left-=bit
        else:
            dest[bit]=dest.get(bit,0)|left
            right-=bit

def meet(left,right):
    a,p=left
    b,q=right
    s=a&b
    if p is None and q is None:
        if a==s:return left
        if b==s:return right
        u={}
        block(u,a^s,b^s)
        return s,freeze(u)
    if left==right or not a and p is None:return left
    if not b and q is None:return right
    u={}
    if p is not None:
        qr=q.rows if q is not None else {}
        for i,js in p.rows.items():
            z=js if i&b else js&(b|qr.get(i,0))
            if z:u[i]=z
    if q is not None:
        for i,js in q.rows.items():
            z=js if i&a else js&a
            if z:u[i]=u.get(i,0)|z
    block(u,a^s,b^s)
    return s,freeze(u)

class Factor:
    def __init__(self,g):
        self.a=[None]*g.m
    def apply(self,v,body,h):
        a=self.a
        r=product(v,a,body)
        if r is None:return False
        old=a[h]
        if old is not None:
            r=meet(old,r)
            if old==r:return False
        a[h]=r
        return True
    def value(self,j):return self.a[j]

def normalized(row):
    return row[0],frozenset(difference(row[1],None))

def intervals(log,n):
    if not log:return None
    active=0
    prior=None
    pairs={}
    singles={}
    first=log[0][0]
    for t,(s,rows) in log:
        if t!=first:
            if s&~active:raise ValueError("singleton appeared after first proof")
            for x in tl.bits(active^s):singles[x]=t
        for v in difference(prior,rows):pairs[v]=(pairs[v][0],t)
        for v in difference(rows,prior):
            if v in pairs or v&s:raise ValueError("non-minimal or duplicate interval")
            pairs[v]=(t,n+1)
        active=s
        prior=rows
    for x in tl.bits(active):singles[x]=n+1
    return first,singles,pairs

def solve(g,request=None):
    return [intervals(z,g.n) for z in tl.events(g,Factor(g),request=request)]

def empty_effective(state,j):
    a=state.a[j]
    return a is None

# These query functions are for proven atoms only. Count and first involve
# pure minimal pairs, not supersets containing a singleton. Point asks whether
# a specific two-source deletion removes the proof, including singleton causes.
def count_rows(state,j):
    r=state.a[j][1]
    return 0 if r is None else r.size
def first_rows(state,j):
    r=state.a[j][1]
    return None if r is None else r.first()
def point_rows(state,j,mask):
    s,r=state.a[j]
    return bool(s&mask) or (r is not None and r.has(mask))
def count_sparse(state,j):
    return len(state.a[j][1])
def first_sparse(state,j):
    return next(iter(state.a[j][1]),None)
def point_sparse(state,j,mask):
    s,p=state.a[j]
    return bool(s&mask) or mask in p

def count_packed(state,j):
    missing=state.all^state.a[j]
    s=((missing>>1)&state.low).bit_count()
    return missing.bit_count()-s-s*(2*state.n-s-1)//2
def first_packed(state,j):
    missing=state.all^state.a[j]
    s=(missing>>1)&state.low
    k=s.bit_count()
    if missing.bit_count()==k+k*(2*state.n-k-1)//2:return None
    while s:
        b=s&-s
        missing &= ~state.inc[b]
        s-=b
    return state.labels[(missing&-missing).bit_length()-1]
def point_packed(state,j,mask):
    # combinations(range(n),2) order in the reference layout.
    a=mask&-mask
    lo=a.bit_length()-1
    hi=(mask^a).bit_length()-1
    pos=state.n+hi+lo*(2*state.n-lo-3)//2
    return not ((state.a[j]>>pos)&1)

METHODS={"sparse":(tl.Sparse,count_sparse,first_sparse,point_sparse),
         "factor":(Factor,count_rows,first_rows,point_rows),
         "warm_packed":(tl.WarmPacked,count_packed,first_packed,point_packed)}
