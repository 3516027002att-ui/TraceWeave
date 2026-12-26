"""Exact sparse updates for the frozen OpenHop skim ranker, plus a shared row encoder.
The gold labels, question metadata and answers are never passed to this module.
"""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
from collections import defaultdict, Counter
from threading import Lock, get_native_id
from concurrent.futures import Future
from openhop_light import index, features, compact, STOP
from openhop_rank import locations,order
from openhop_wire import question,record,native,floor,read
import numpy as np

class Postings:
    """Compile all query-independent columns, including zeros.
    Only touched sentence entries receive query-dependent lexical updates.
    ALL rows, even ones with no overlapping words, still get a score.
    """
    def __init__(self,ix):
        forms,terms,loc,units,docs,by,inc,out,assoc=ix
        self.ix=ix
        self.title=defaultdict(list)
        self.post=defaultdict(list)
        self.row_doc=[]
        self.size=len(units)
        self.base=np.zeros((self.size,29),dtype=np.float32)
        for i,t in enumerate(forms):
            if t:self.title[t[0]].append(i)
        self.links=[(k,a) for k,a in enumerate(assoc) if a]
        for k,(i,j) in enumerate(loc):
            w,b=units[k]
            self.row_doc.append(i)
            z=self.base[k]
            z[0]=len(terms[i]);z[8]=len(by[i]);z[13]=len(inc[i]);z[16]=len(out[i])
            z[19]=j;z[20]=b;z[24]=len(w&terms[i]);z[27]=len(assoc[k])
            prev=units[k-1][0] if j else ()
            for t in w-STOP:
                novel=t not in terms[i]
                self.post[t].append((k,int(novel),int(novel and t not in prev)))
        self.row_doc=np.asarray(self.row_doc,dtype=np.intp)
        self.inv_len=np.array([max(b,1) for w,b in units],dtype=np.float64)
        self.npost=sum(map(len,self.post.values()))

    def query(self,question_text,op=None):
        forms,terms,loc,units,docs,by,inc,out,assoc=self.ix
        ws=compact(question_text)
        q=set(ws)-STOP
        exact=[0]*len(forms)
        for m,t in enumerate(ws):
            for i in self.title.get(t,()):
                v=forms[i]
                if ws[m:m+len(v)]==v:exact[i]=1
        qhits=[len(q&a) for a in terms]
        match=[q & d for d in docs]
        dhits=[len(h) for h in match]
        alpha=[3*t+h+h/max(1,len(s))+.3*d for t,h,s,d in zip(exact,qhits,terms,dhits)]
        roles=int('both' in ws or 'or' in ws or 'same' in ws)
        best=max(alpha,default=0)
        keep=sum(exact)
        A=self.base.copy()
        sh=[0]*self.size
        fresh=[0]*self.size
        change=[0]*self.size
        for w in q:
            for k,u,v in self.post.get(w,()):
                sh[k]+=1;fresh[k]+=u;change[k]+=v
        doc=[]
        for i,ids in enumerate(by):
            hm=qhits[i]; dh=dhits[i];a=alpha[i]
            vals=[hm,hm/max(1,len(terms[i])),dh,dh-hm,exact[i],a-best,
                  max((sh[k] for k in ids),default=0),int(a==best),keep,len(q),roles]
            for near in (inc[i],out[i]):
                if not near:vals.extend((0.,0.))
                else:vals.extend((max(alpha[t] for t in near),max(len(match[t]-docs[i]) for t in near)))
            doc.append(vals)
        B=np.asarray(doc,dtype=np.float32)[self.row_doc]
        A[:,1:8]=B[:,:7];A[:,9:13]=B[:,7:11];A[:,14:16]=B[:,11:13];A[:,17:19]=B[:,13:15]
        A[:,21]=sh;A[:,22]=fresh;A[:,23]=A[:,21]/self.inv_len;A[:,25]=A[:,21]-B[:,6];A[:,26]=change
        for k,near in self.links:
            A[k,28]=max(alpha[t] for t in near)
        if op is not None:
            op.update(post_occurrences=sum(sh),touched_rows=sum(bool(t) for t in sh),
                      title_word_hits=sum(qhits),doc_word_hits=sum(dhits))
        return A

class Memo:
    """One shared allocation per demanded record. Safe concurrent misses."""
    def __init__(self,parallel=False):
        self.cache={}
        self.lock=Lock() if parallel else None
    def get(self,k,make):
        if self.lock is None:
            if k in self.cache:return self.cache[k],False
            r=self.cache[k]=make()
            return r,True
        with self.lock:
            entry=self.cache.get(k)
            if entry is None:
                self.cache[k]=entry=Future()
                first=True
            else:first=False
        if first:
            try:entry.set_result(make())
            except BaseException as exc:entry.set_exception(exc);raise
        return entry.result(),first

def pack(tk,q,c,loc,rank,ids_memo,meta_memo,bound_memo,op=None):
    head=question(q)
    ids=native(tk,head)
    count=len(head.encode())
    l,r=256-len(ids),1024-count
    if op is not None:op.update(head_ids=len(ids),head_bytes=count)
    if l<0 or r<0:return (),[],''
    kept=[];parts=[head]
    def row():
        z=record(c,*loc[k])
        return z,len(z.encode())
    for k in rank:
        if l<6 or r<8:break
        (s,n),fresh=meta_memo.get(k,row) if meta_memo is not None else (row(),True)
        if op is not None:op.update(scans=1,rows_built=int(fresh),row_bytes_built=n if fresh else 0)
        if n>r:continue
        if l<min(n,80):
            a,built=bound_memo.get(k,lambda:floor(s)) if bound_memo is not None else (floor(s),True)
            if op is not None:op.update(floors=int(built),bound_checks=1)
            if a>l:continue
        vec,miss=ids_memo.get(k,lambda:native(tk,s)) if ids_memo is not None else (native(tk,s),True)
        if op is not None:
            op.update(row_requests=1,row_calls=int(miss),row_ids=len(vec) if miss else 0,
                      row_requested_ids=len(vec),row_input=n if miss else 0)
        if len(vec)<=l:
            kept.append(k);parts.append(s);ids.extend(vec)
            l-=len(vec);r-=n
    return tuple(kept),ids,''.join(parts)

def receive(tk,msg):
    k,ids,raw=msg
    if not raw:
        assert not k and not ids
        return None
    payload=raw.encode()
    line=payload.decode()
    q,ev=read(line)
    assert native(tk,line)==ids and len(ev)==len(k) and len(ids)<=256 and len(payload)<=1024
    return q,ev

def merge(contexts):
    """First-occurrence order. Distinguish different bodies under the same title."""
    c={'title':[],'sentences':[]}
    seen=set()
    for pool in contexts:
        for t,a in zip(pool['title'],pool['sentences'],strict=True):
            key=(t,tuple(a))
            if key in seen:continue
            seen.add(key)
            c['title'].append(t);c['sentences'].append(a)
    return c

ARMS=('private','lines','index','metadata','post')
def run(tk,models,contexts,questions,arm,pool=None,check=False):
    # One batch of <=8 queries. No cross-batch cache.
    assert arm in ARMS and len(questions)==len(models)
    parallel=pool is not None
    c=merge(contexts)
    loc=locations(c)
    ix=index(c) if arm in ('index','metadata','post') else None
    post=Postings(ix) if arm=='post' else None
    rows=Memo(parallel) if arm!='private' else None
    if arm in ('metadata','post'):
        meta,bnd=Memo(parallel),Memo(parallel)
    else:meta=bnd=None
    op=Counter() if check else None
    if check:
        op.update(questions=len(questions),groups=1,docs=len(c['title']),sentences=len(loc),
                  raw_docs=sum(len(v['title']) for v in contexts),
                  indexed_rows=len(loc)*(len(questions) if ix is None else 1),
                  ranked_rows=len(loc)*len(questions),post_build=post.npost if post else 0)
    def lane(i):
        if parallel:gate.wait(timeout=60)
        cur=Counter() if check else None
        q=questions[i]
        X=(post.query(q,cur) if post else features(ix if ix is not None else index(c),q))
        p=models[i].predict(X,num_threads=1).tolist()
        seq=order(p)
        msg=pack(tk,q,c,loc,seq,rows,meta,bnd,cur)
        decoded=receive(tk,msg)
        if check:
            cur.update(submitted_ids=len(msg[1]),submitted_bytes=len(msg[2].encode()),submitted_rows=len(msg[0]))
        return (seq,msg,decoded,(cur,X,p,get_native_id()) if check else None)
    if parallel:
        from threading import Barrier
        gate=Barrier(len(questions))
        out=list(pool.map(lane,range(len(questions))))
    else:out=[lane(i) for i in range(len(questions))]
    if check:
        for y in out:op.update(y[-1][0])
        if parallel:assert len({y[-1][-1] for y in out})==len(questions)
        if rows is not None:assert len(rows.cache)==op['row_calls']
        if meta is not None:assert len(meta.cache)==op['rows_built'] and len(bnd.cache)==op['floors']
    return out,op
