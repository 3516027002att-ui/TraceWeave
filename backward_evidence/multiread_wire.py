"""A self-contained stream of native token IDs and source coordinates.
The receiver needs the shared tokenizer and protocol only. No article, questions or labels.
"""
from collections import Counter
from time import perf_counter_ns as now
import multiread_rank as rank
def varint(buf,x):
    assert isinstance(x,int) and x>=0
    while x>=128:
        buf.append((x&127)|128)
        x>>=7
    buf.append(x)
def loadint(it):
    z=0
    for shift in range(0,64,7):
        v=next(it)
        z|=(v&127)<<shift
        if v<128:return z
    raise ValueError('integer too long')
def putfield(buf,ids):
    varint(buf,len(ids))
    for i in ids:varint(buf,i)
def readfield(it):
    return [loadint(it) for _ in range(loadint(it))]
def frame(tok,texts):
    return [v.ids for v in tok.encode_batch(texts,add_special_tokens=False)] if texts else []
def encode_frame(buf,static,new,req,mapping):
    """Three presence-independent sections. Query IDs are original UTF-8 strings."""
    before=len(buf)
    buf.append(int(static is not None))
    if static is not None:
        n,title=static
        varint(buf,n)
        putfield(buf,title)
    a=len(buf)
    varint(buf,len(new))
    for i,start,end,ids in new:
        varint(buf,i)
        varint(buf,start)
        varint(buf,end)
        putfield(buf,ids)
    b=len(buf)
    key,fields=req
    key=key.encode('utf8')
    varint(buf,len(key));buf.extend(key)
    varint(buf,len(fields))
    for ids in fields:putfield(buf,ids)
    c=len(buf)
    varint(buf,len(mapping))
    for i in mapping:varint(buf,i)
    return (a-before,b-a,c-b,len(buf)-c)
class Receiver:
    def __init__(self,tok):
        self.tok=tok
        self.cache={}
        self.title=None
    def accept(self,payload):
        it=iter(payload)
        if next(it):
            self.n=loadint(it)
            self.title=self.tok.decode(readfield(it),skip_special_tokens=False)
            self.cache={}
        assert self.title is not None
        for _ in range(loadint(it)):
            i,start,end=loadint(it),loadint(it),loadint(it)
            assert 0<=i<self.n and i not in self.cache
            s=self.tok.decode(readfield(it),skip_special_tokens=False)
            assert len(s)==end-start
            self.cache[i]=(i,start,end,s)
        key=bytes(next(it) for _ in range(loadint(it))).decode('utf8')
        fields=[self.tok.decode(readfield(it),skip_special_tokens=False) for _ in range(loadint(it))]
        rows=tuple(self.cache[loadint(it)] for _ in range(loadint(it)))
        assert next(it,None) is None
        return self.title,key,fields[0],tuple(fields[1:]),rows

def deliver(title,source,queries,model,tok,method,arm,k=3):
    """Per-query streaming delivery. Never inspect future query strings."""
    counts=Counter()
    phase=Counter()
    requests=[]
    packets=[]
    cuts=[]
    rx=Receiver(tok)
    cached=set()
    seen_title=False
    eager=arm in ('eager','full')
    fresh=arm=='separate'
    reencode=arm in ('separate','index')
    total=now()
    for j,(key,q,options) in enumerate(queries):
        if fresh or not j:
            t=now()
            rows=rank.split(source)
            phase['split']+=now()-t
            t=now()
            idx=rank.Index(rows,method)
            phase['index']+=now()-t
            counts['index_builds']+=1
            if eager:
                t=now()
                full=frame(tok,[s for _,_,s in rows])
                phase['article_encode']+=now()-t
                counts.update(article_fields=len(rows),article_ids=sum(map(len,full)))
        t=now()
        result=idx.rank(q,options,method,model)
        selected=tuple(sorted(result[:k]))
        phase['rank']+=now()-t
        t=now()
        fields=frame(tok,[q,*options])
        phase['query_encode']+=now()-t
        counts['query_ids']+=sum(map(len,fields))
        static=None
        if reencode or not j:
            t=now()
            title_ids=tok.encode(title,add_special_tokens=False).ids
            phase['title_encode']+=now()-t
            static=(len(rows),title_ids)
            counts['title_ids']+=len(title_ids)
            cached.clear()
        if arm=='full' and not j:send=list(range(len(rows)))
        else:send=[i for i in selected if i not in cached]
        if eager:values=[full[i] for i in send]
        else:
            t=now()
            values=frame(tok,[rows[i][2] for i in send])
            phase['article_encode']+=now()-t
            counts.update(article_fields=len(send),article_ids=sum(map(len,values)))
        cached.update(send)
        counts['transmitted_article_fields']+=len(send)
        counts['transmitted_article_ids']+=sum(map(len,values))
        counts['mapped_fields']+=len(selected)
        t=now()
        buf=bytearray()
        new=[(i,*rows[i][:2],v) for i,v in zip(send,values,strict=True)]
        n1,n2,n3,n4=encode_frame(buf,static,new,(key,fields),selected)
        packet=bytes(buf)
        phase['serialize']+=now()-t
        t=now()
        result=rx.accept(packet)
        phase['receive']+=now()-t
        requests.append(result)
        packets.append(packet)
        counts.update(bytes=len(packet),static_bytes=n1,evidence_bytes=n2,query_bytes=n3,mapping_bytes=n4)
        cuts.append((now()-total,counts['bytes'],counts['article_ids'],counts['transmitted_article_ids']))
    phase['total']=now()-total
    return requests,packets,counts,phase,cuts
