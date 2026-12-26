"""Question plus self-contained evidence packet. Each row contains the
candidate document number, sentence number, literal title and sentence.
Exact costs include headers, fields, separators and original whitespace.
"""
import unicodedata,re,regex
from itertools import chain
from openhop_rank import locations

PIECES=regex.compile(r"\p{L}+|\p{N}")
ASCII=re.compile('[A-Za-z]+|[0-9]')
def quote(text):
    return text.replace('\\','\\\\').replace('\n','\\n').replace('\t','\\t').replace('\r','\\r')
def unquote(s):
    return re.sub(r'\\([\\ntr])',lambda m:dict(n='\n',t='\t',r='\r').get(m[1],'\\'),s)
def question(q):return 'Q\t'+quote(q)+'\n'
def record(c,i,j):return 'E\t'+str(i)+'\t'+str(j)+'\t'+quote(c['title'][i])+'\t'+quote(c['sentences'][i][j])+'\n'
def fulltext(q,c):
    """Compact unsegmented paragraph baseline. No sentence positions."""
    return question(q)+''.join('D\t'+str(i)+'\t'+quote(s)+'\t'+quote(''.join(c['sentences'][i]))+'\n' for i,s in enumerate(c['title']))
def read(s):
    parts=s.split('\n')
    assert not parts[-1] and parts[0].startswith('Q\t')
    out={}
    for row in parts[1:-1]:
        k,i,j,title,text=row.split('\t')
        assert k=='E' and (int(i),int(j)) not in out
        out[int(i),int(j)]=(unquote(title),unquote(text))
    return unquote(parts[0][2:]),out
def native(tk,s):return tk.encode(s,add_special_tokens=False).ids
def floor(s):
    # Under this tokenizer, distinct runs of Unicode letters and each
    # separate Unicode number occupy disjoint pretoken(s). First two
    # tabs before digits and the final newline each cost >=1 more ID.
    # Escaped rows cannot cross added tokens; conservative fallback for '<'.
    if '<' in s:return 1
    if s.isascii():return 3+len(ASCII.findall(s))
    x=unicodedata.normalize('NFC',s)
    return 3+len(PIECES.findall(x))
class Full:
    def __init__(self,tk,q,c):
        self.tk=tk;self.q=q;self.c=c
        self.loc=locations(c)
        self.head=question(q);self.base=native(tk,self.head)
        self.rows=[record(c,*k) for k in self.loc]
        self.enc=[native(tk,s) for s in self.rows]
        self.lo=[floor(s) for s in self.rows]
        self.ids=list(map(len,self.enc))
        self.bytes=[len(s.encode()) for s in self.rows]
        assert all(a>=b for a,b in zip(self.ids,self.lo))
        self.total=(len(self.base)+sum(self.ids),len(self.head.encode())+sum(self.bytes))
        assert self.joined(range(len(self.rows)))==native(tk,self.head+''.join(self.rows))
    def joined(self,kept):return self.base+list(chain.from_iterable(self.enc[k] for k in kept))
    def costs(self,kept):
        return len(self.base)+sum(self.ids[k] for k in kept),len(self.head.encode())+sum(self.bytes[k] for k in kept)
    def verify(self,kept):
        text=self.head+''.join(self.rows[k] for k in kept)
        ids=self.joined(kept)
        assert ids==native(self.tk,text) and (len(ids),len(text.encode()))==self.costs(kept)
        q,x=read(text)
        assert q==self.q and list(x)==[self.loc[k] for k in kept]
        for (i,j),(a,b) in x.items():
            assert a==self.c['title'][i] and b==self.c['sentences'][i][j]
        return ids,text
def greedy(W,rank,budget,freeze=(),stop=False):
    u,v=W.costs(freeze)
    ids,bs=budget
    if u>ids or v>bs:return ()
    out=list(freeze)
    for k in rank:
        if k in freeze:continue
        if u+W.ids[k]>ids or v+W.bytes[k]>bs:
            if stop:break
            continue
        u+=W.ids[k];v+=W.bytes[k];out.append(k)
    return tuple(out)
def lazy(tk,q,c,rank,budget,mode,op=None):
    head=question(q)
    ids=native(tk,head)
    loc=locations(c)
    left,right=budget[0]-len(ids),budget[1]-len(head.encode())
    if op is not None:op.update(native_ids=len(ids),calls=1,bytes_in=len(head.encode()))
    if left<0 or right<0:return (),[], ''
    out=[];lines=[head]
    if mode=='eager':
        src=[record(c,*z) for z in loc]
        parts=[native(tk,s) for s in src]
        if op is not None:op.update(native_ids=sum(map(len,parts)),calls=len(src),bytes_in=sum(len(s.encode()) for s in src))
    for k in rank:
        if left<1 or right<8:break
        if mode=='floor' and left<6:break # E, first two tabs, two digits and final newline
        s=src[k] if mode=='eager' else record(c,*loc[k])
        n=len(s.encode())
        if n>right:
            if op is not None:op['byte_skips']+=1
            continue
        if mode=='floor' and left<min(n,80) and floor(s)>left:
            if op is not None:op['bound_skips']+=1
            continue
        enc=parts[k] if mode=='eager' else native(tk,s)
        if op is not None and mode!='eager':op.update(native_ids=len(enc),calls=1,bytes_in=n)
        if len(enc)>left:continue
        ids.extend(enc);lines.append(s);out.append(k)
        left-=len(enc);right-=n
    return tuple(out),ids,''.join(lines)
def direct(tk,q,c,rank):
    loc=locations(c)
    packet=question(q)+''.join(record(c,*loc[k]) for k in rank)
    return tuple(rank),native(tk,packet),packet
