"""Inference sees only question and candidate title/sentence strings.
No title dictionary, pretrained text encoder, gold type, or native IDs.
"""
import re,math,unicodedata
from collections import Counter,defaultdict
import numpy as np

WORD=re.compile(r"[^\W_]+",re.UNICODE)
TAIL=re.compile(r"\s*\([^()]*\)\s*$")
STOP=set("""a the of an and is was were are or by in at as on into out to from its it for has also
have had be do does who which there this what when why how where did that his her their 
whose both which all with he she its they about in than but can at being been first last two 
between any so other most during known many number named name year born former more earlier
you they those these that no same s d t film""".split())
QTYPE=["what","when","where","who","which","how","was","is","are","did","were","do"]
def words(s):
    return tuple(WORD.findall(unicodedata.normalize('NFKC',s).casefold()))
def stems(seq):
    return frozenset(z[:-3] if len(z)>6 and z.endswith('ing') else z[:-2] if len(z)>5 and z.endswith('ed') else z[:-1] if len(z)>4 and z.endswith('s') else z for z in seq if z not in STOP)
def contains(seq,key):
    return bool(key) and any(seq[i:i+len(key)]==key for i,w in enumerate(seq) if w==key[0])
def count_ngrams(seq,n):
    return frozenset(zip(*(seq[i:] for i in range(n))))
def bm25(q,rows):
    df=Counter()
    tf=[Counter(r) for r in rows]
    for t in tf:df.update(t.keys())
    n=len(rows)
    avg=sum(map(len,rows))/(n or 1) or 1
    idf={w:math.log((n+1)/(df[w]+.5)) for w in sorted(set(q)) if w in df}
    return [sum(wt*t[w]*2.2/(t[w]+.3+.9*len(s)/avg) for w,wt in idf.items() if w in t) for t,s in zip(tf,rows)]

def locations(c):
    return [(i,j) for i,row in enumerate(c['sentences']) for j in range(len(row))]

def science(question,c):
    """Direct lexical scores, sentence position, coverage of rare question
    terms, and title anchoring. No corpus-fitted identity features.
    """
    ts=c['title']
    q=words(question)
    q2=count_ngrams(q,2)
    q3=count_ngrams(q,3)
    qs=stems(q)
    Q=set(q)
    qfirst=q[0] if q else ''
    kinds=[int(qfirst==w) for w in QTYPE]+[int('both' in Q),int('or' in Q),int('and' in Q),
            int('same' in Q),int('born' in Q),int('between' in Q),len(q),len(qs)]
    titles=list(map(words,ts))
    forms=[words(TAIL.sub('',s)) or words(s) for s in ts]
    tset=[stems(t) or set(t) for t in forms]
    loc=locations(c)
    sents=[words(c['sentences'][i][j]) for i,j in loc]
    by=[[] for _ in ts]
    for k,(i,j) in enumerate(loc):by[i].append(k)
    docs=[t+tuple(w for k in ids for w in sents[k]) for t,ids in zip(titles,by)]
    dfs=Counter()
    dsets=list(map(stems,docs))
    for a in dsets:dfs.update(a)
    idf={t:math.log((1+len(ts))/(dfs[t]+.5)) for t in sorted(qs)}
    def wt(terms):return sum(idf[t] for t in sorted(terms))
    db=bm25(qs,docs)
    sb=bm25(qs,sents)
    tb=bm25(qs,titles)
    tbm=bm25(qs,[titles[i]+s for (i,j),s in zip(loc,sents)])
    tmatch=[int(contains(q,t)) for t in forms]
    hit=[s&qs for s in dsets]
    targ=[t&qs for t in tset]
    strength=[3*tmatch[i]+len(targ[i])/max(1,len(tset[i]))+wt(targ[i])+.25*wt(hit[i]) for i in range(len(ts))]
    sn=list(map(stems,sents))
    local=[]
    basics=[]
    dc=[]
    for i,ids in enumerate(by):
        score=[sb[k] for k in ids] or [0.]
        a=strength[i]
        tokens=tset[i]
        extras=qs-tokens
        dc.append([len(ids),len(docs[i]),len(tokens),len(titles[i]),tmatch[i],int(contains(q,titles[i])),
              len(targ[i]),wt(targ[i]),len(targ[i])/max(1,len(tokens)),int(not tokens-qs),
              len(hit[i]),wt(hit[i]),len(hit[i]&extras),wt(hit[i]&extras),
              len(q2&count_ngrams(docs[i],2)),len(q3&count_ngrams(docs[i],3)),db[i],tb[i],max(score),a,
              sum(v>a for v in strength),sum(v>db[i] for v in db),sum(tmatch)-tmatch[i],
              max(strength[:i]+strength[i+1:] or [0])-a,max(db[:i]+db[i+1:] or [0])-db[i],
              max([wt(hit[i]|s) for j,s in enumerate(hit) if j!=i] or [0])])
    for k,(i,j) in enumerate(loc):
        s=sents[k]
        h=sn[k]&qs
        rem=h-tset[i]
        p=sn[k-1]&qs if j>0 else set()
        near=sn[k+1]&qs if j+1<len(by[i]) else set()
        cap=c['sentences'][i][j].lstrip()
        dv=dc[i]
        local.append([j,j/max(1,len(by[i])),len(s),len(sn[k]),len(h),wt(h),len(rem),wt(rem),
                     len(h)/max(1,len(sn[k])),len(h)/max(1,len(qs)),len(h-targ[i]-p),len((p|near)-targ[i]),
                     len(tset[i]&sn[k]),int(contains(s,forms[i])),len(count_ngrams(s,2)&q2),len(count_ngrams(s,3)&q3),
                     sb[k],tbm[k],sb[k]-dv[18],sum(sb[l]>sb[k] for l in by[i]),sum(v>tbm[k] for v in tbm),
                     int(any(t.isdigit() and len(t)==4 for t in s)),sum(w[0].isupper() for w in cap.split()),
                     int(bool(s) and s[0] in ('he','she','they','it','his','her','in','the')),int('born' in s),
                     int('is' in s or 'was' in s)])
        basics.append(dv+local[-1]+kinds)
    return dict(loc=loc,by=by,sents=sents,docs=docs,titles=titles,forms=forms,tset=tset,
                qs=qs,hit=hit,targ=targ,sn=sn,sb=sb,db=db,tbm=tbm,tmatch=tmatch,strength=strength,basic=basics,
                q=q,idf=idf)

def network(v):
    """Build title occurrences by indexed first word, then document/sentence links.
    Keep direction: k in i mentions j. Prefix-rank and reverse-rank are features,
    never treated as formal entailment.
    """
    forms=v['forms']; tset=v['tset'];loc=v['loc']
    index=defaultdict(list)
    for i,t in enumerate(forms):
        if t and (len(t)>1 or (t[0] not in STOP and len(t[0])>=2)):index[t[0]].append(i)
    incoming=[set() for _ in forms]
    outgoing=[set() for _ in forms]
    mentions=[set() for _ in loc]
    links={}
    for k,(i,j) in enumerate(loc):
        s=v['sents'][k]
        for pos,w in enumerate(s):
            for target in index.get(w,()):
                if target!=i and s[pos:pos+len(forms[target])]==forms[target]:
                    outgoing[i].add(target)
                    incoming[target].add(i)
                    mentions[k].add(target)
                    links.setdefault((i,target),[]).append(k)
    # A symmetric control forgets the orientation of every document edge.
    return incoming,outgoing,mentions,links

def channels(v,g,mode):
    a=v['strength'];p=v['db']; H=v['hit']; Q=v['qs']; idf=v['idf']
    by=v['by']; loc=v['loc']; t=v['tmatch']; sb=v['sb'];sn=v['sn']
    incoming,outgoing,mentions,links=g
    if mode=='undirected':
        incoming=outgoing=[x|y for x,y in zip(incoming,outgoing)]
    elif mode=='transpose':incoming,outgoing=outgoing,incoming
    def summary(i,neighbors):
        if not neighbors:return [0.]*9
        u=set.union(*(set(H[j]) for j in neighbors))-H[i]
        return [len(neighbors),max(a[j] for j in neighbors),max(p[j] for j in neighbors),
                sum(t[j] for j in neighbors),max(len(H[j]-H[i]) for j in neighbors),
                max(len(H[i]|H[j]) for j in neighbors),len(u),sum(idf[w] for w in sorted(u)),
                max(len(v['targ'][j]) for j in neighbors)]
    extra=[]
    for i,ids in enumerate(by):
        sym=outgoing[i]|incoming[i]
        # For both directed and symmetric versions keep the same sentence
        # attributions. Only the *document-level* edge orientation is ablated.
        evidence=[k for j in sym for pair in ((j,i),(i,j)) for k in links.get(pair,())]
        extra.append(summary(i,incoming[i])+summary(i,outgoing[i])+[
           len(evidence),max([sb[k] for k in evidence] or [0]),max([len(sn[k]&Q) for k in evidence] or [0]),
           max([a[j]+a[i]+len(H[i]|H[j]) for j in sym] or [0]),max([a[j] for j in sym] or [0])])
    return [extra[i]+summary(i,mentions[k])+[
         max([a[i]+a[j]+len((sn[k]|sn[l])&Q) for j in mentions[k] for l in by[j]] or [0]),
         max([len((sn[k]&Q)-H[j]) for j in mentions[k]] or [0])] for k,(i,j) in enumerate(loc)]

def heuristic(v,network):
    inc,out,mentions,links=network
    a=v['strength'];h=v['hit'];loc=v['loc'];m=v['tmatch'];s=v['sb'];b=v['tbm']
    # Transparent directed lexical proxy. Select a likely document pair and
    # use a title occurrence in the source as its witness.
    pairs=[(a[i]+a[j]+len(h[i]|h[j])+2.7*int(bool(links.get((i,j))))+.5*int(a[i]>a[j]),i,j)
           for i in range(len(a)) for j in range(len(a)) if i!=j]
    val,u,w=max(pairs,default=(0,0,0))
    return [2*int(i in (u,w))+1.8*int(i==u and w in mentions[k])+
            .16*a[i]+.17*b[k]+.13*s[k]+.78/(1+j) for k,(i,j) in enumerate(loc)]
def matrix(v,g,mode):
    a=v['basic']
    if mode=='local':return np.asarray(a,dtype=np.float32)
    return np.asarray([x+y for x,y in zip(a,channels(v,g,mode))],dtype=np.float32)
def order(score):
    return sorted(range(len(score)),key=lambda i:(-score[i],i))
def simple(question,c):
    q=stems(words(question))
    loc=locations(c)
    titles=[words(t) for t in c['title']]
    return bm25(q,[titles[i]+words(c['sentences'][i][j]) for i,j in loc])
