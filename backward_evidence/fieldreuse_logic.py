"""Per-request exact reuse for the pinned openhop wire format.

Call seam_core.tokenizer() once. No tokenizer mutation, padding or truncation.
Only the fixed prefix table and control matcher are shared. Rows that miss
the conservative certificates are handed back to the native whole-row path.
"""
from __future__ import annotations
from openhop_wire import question,record,locations,floor,lazy
from seam_core import controls,tokenizer

CAP=(256,1024)
KINDS=('floor','prefix','split','joint','title')
ALPHABET='E\t0123456789'

def prepare(tk):
    ctrl,_=controls(tk)
    table={}
    for ch in ALPHABET:
        e=tk.encode(ch,add_special_tokens=False)
        if len(e.ids)!=1 or e.offsets!=[(0,1)]:
            raise ValueError('Unexpected singleton')
        table[ch]=e.ids[0]
    pre={}
    for i in range(10):
        for j in range(85):
            s=f'E\t{i}\t{j}'
            pre[i,j]=([table[c] for c in s],[(k,k+1) for k in range(len(s))])
    return pre,ctrl

def safe_end(tk,b):
    # b is a tab followed by the escaped title. This is a sufficient,
    # deliberately closed subset of non-White_Space after normalization.
    if len(b)<2:return False
    ch=b[-1]
    if ch.isascii():return '!'<=ch<='~'
    ch=tk.normalizer.normalize_str(b)[-1]
    return ('!'<=ch<='~' or '\u00a1'<=ch<='\u024f' or
            '\u4e00'<=ch<='\u9fff' or ch=='\u2026')

def encode(tk,s,offsets):
    z=tk.encode(s,add_special_tokens=False)
    return z.ids,z.offsets if offsets else None

def flatten(parts,start=0):
    return [(x+base,y+base) for (_,offs),k in parts for base in (k+start,) for x,y in offs]

class Fields:
    __slots__=('tk','prefix','ctrl','mode','offsets','titles','bodies','events')
    def __init__(self,tk,ready,mode,offsets=False,events=None):
        self.tk=tk
        self.prefix,self.ctrl=ready
        self.mode=mode
        self.offsets=offsets
        self.events=events
        self.titles={}
        self.bodies={}

    def whole(self,s,why):
        if self.events is not None:self.events[why]+=1
        return ((encode(self.tk,s,self.offsets),0),)

    def row(self,s,pos):
        m=self.mode
        if m=='floor':return self.whole(s,'floor')
        a=self.prefix.get(pos)
        if a is None:return self.whole(s,'fallback_number')
        if '<' in s and self.ctrl.search(s):return self.whole(s,'fallback_control')
        l=len(a[0])
        tk=self.tk
        offs=self.offsets
        if m=='prefix':
            if self.events is not None:self.events['prefix']+=1
            return (a,0),(encode(tk,s[l:],offs),l)
        j=s.index('\t',l+1)
        b=s[l:j]
        u=self.titles.get(b)
        if u is None and not safe_end(tk,b):
            return self.whole(s,'fallback_title')
        c=s[j:]
        v=self.bodies.get(c) if m!='title' else None
        if self.events is not None:
            self.events[('both_hit','miss_title','miss_body','both_miss')[
                (u is None)+2*(v is None)]]+=1
        if m!='split' and u is None and v is None:
            t=tk.encode(s[l:],add_special_tokens=False)
            # char_to_token is indexed by the ORIGINAL character offset.
            # No token may straddle the tab. NFC can leave a gap just before it.
            k=t.char_to_token(j-l)
            if k is None or k<1 or t.token_to_chars(k)[0]!=j-l or t.token_to_chars(k-1)[1]>j-l:
                return self.whole(s,'fallback_cut')
            ids=t.ids
            z=t.offsets if offs else None
            self.titles[b]=(ids[:k],z[:k] if offs else None)
            if m!='title':
                # Preserve the original frame. Shift it only if this body
                # recurs and the row is actually admitted.
                self.bodies[c]=((ids[k:],z[k:] if offs else None),j-l)
            return (a,0),((ids,z),l)
        if u is None:
            u=self.titles[b]=encode(tk,b,offs)
        if v is None:
            v=(encode(tk,c,offs),0)
            if m!='title':self.bodies[c]=v
        return (a,0),(u,l),(v[0],j-v[1])

def floor_spans(tk,q,c,rank,budget):
    """Straight extension of lazy('floor') for the second output contract."""
    head=question(q)
    t=tk.encode(head,add_special_tokens=False)
    ids=t.ids
    loc=locations(c)
    left,right=budget[0]-len(ids),budget[1]-len(head.encode())
    if left<0 or right<0:return (),[],'',[]
    out=[]
    lines=[head]
    start=len(head)
    spans=t.offsets
    for k in rank:
        if left<6 or right<8:break
        s=record(c,*loc[k])
        n=len(s.encode())
        if n>right:continue
        if left<min(n,80) and floor(s)>left:continue
        t=tk.encode(s,add_special_tokens=False)
        z=t.ids
        if len(z)>left:continue
        ids.extend(z)
        spans.extend([(x+start,y+start) for x,y in t.offsets])
        start+=len(s)
        lines.append(s)
        out.append(k)
        left-=len(z)
        right-=n
    return tuple(out),ids,''.join(lines),spans

def send(tk,ready,q,c,rank,budget=CAP,mode='joint',offsets=False,events=None,audit=None):
    """Original ID-only contract, or additionally return character offsets."""
    if mode not in KINDS:raise ValueError(mode)
    if mode=='floor' and audit is None and events is None:
        return floor_spans(tk,q,c,rank,budget) if offsets else lazy(tk,q,c,rank,budget,'floor')
    fields=Fields(tk,ready,mode,offsets,events)
    head=question(q)
    ids,spans=encode(tk,head,offsets)
    loc=locations(c)
    left,right=budget[0]-len(ids),budget[1]-len(head.encode())
    if left<0 or right<0:return ((),[],'',[]) if offsets else ((),[],'')
    out=[]
    lines=[head]
    start=len(head)
    for k in rank:
        if left<6 or right<8:break
        pos=loc[k]
        s=record(c,*pos)
        n=len(s.encode())
        if n>right:
            if events is not None:events['byte_skips']+=1
            continue
        if left<min(n,80) and floor(s)>left:
            if events is not None:events['bound_skips']+=1
            continue
        parts=fields.row(s,pos)
        size=sum(len(p[0]) for p,_ in parts)
        if audit is not None:audit(k,s,parts,size<=left)
        if size>left:continue
        for p,_ in parts:ids.extend(p[0])
        if offsets:
            spans.extend(flatten(parts,start))
            start+=len(s)
        lines.append(s)
        out.append(k)
        left-=size
        right-=n
    result=tuple(out),ids,''.join(lines)
    return (*result,spans) if offsets else result
