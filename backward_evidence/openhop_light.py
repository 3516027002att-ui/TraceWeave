"""Small query-conditioned link rankers. Fast path uses sets of content words.
May also share a question-independent index over the same candidate paragraphs.
"""
from openhop_rank import STOP,WORD,TAIL
from collections import defaultdict
import numpy as np

def compact(s):
    return tuple(WORD.findall(s.casefold()))

def index(c,extra=True):
    forms=[compact(TAIL.sub('',s)) or compact(s) for s in c['title']]
    terms=[set(t)-STOP or set(t) for t in forms]
    loc=[]
    units=[]
    assoc=[]
    docs=[]
    by=[]
    heads=defaultdict(list)
    if extra:
        for i,t in enumerate(forms):
            if t and (len(t)>1 or (t[0] not in STOP and len(t[0])>=2)):
                heads[t[0]].append(i)
    inc=[set() for _ in forms]
    out=[set() for _ in forms]
    for i,row in enumerate(c['sentences']):
        body=set(terms[i])
        ids=[]
        for j,s in enumerate(row):
            ws=compact(s)
            parts=set(ws)
            body.update(parts)
            links=set()
            if extra:
                for w in parts & heads.keys():
                    for k in heads[w]:
                        if i==k:continue
                        t=forms[k]
                        if len(t)==1 or any(ws[m:m+len(t)]==t for m,a in enumerate(ws) if a==w):
                            links.add(k)
                            inc[k].add(i)
                            out[i].add(k)
            ids.append(len(units))
            loc.append((i,j))
            units.append((parts,len(ws)))
            assoc.append(links)
        by.append(ids)
        docs.append(body)
    return forms,terms,loc,units,docs,by,inc,out,assoc

def features(ix,question,extra=True):
    forms,terms,loc,units,docs,by,inc,out,assoc=ix
    ws=compact(question)
    q=set(ws)-STOP
    qhits=[len(q&a) for a in terms]
    dhits=[len(q&a) for a in docs]
    exact=[int(bool(t) and any(ws[m:m+len(t)]==t for m,x in enumerate(ws) if x==t[0])) for t in forms]
    sh=[len(q&a) for a,b in units]
    alpha=[3*t+h+h/max(1,len(s))+.3*d for t,h,s,d in zip(exact,qhits,terms,dhits)]
    roles=int('both' in ws or 'or' in ws or 'same' in ws)
    dim=len(q)
    keep=sum(exact)
    best=max(alpha,default=0)
    shared=[]
    for i,ids in enumerate(by):
        dh=dhits[i]
        hm=qhits[i]
        a=alpha[i]
        vals=[len(terms[i]),hm,hm/max(1,len(terms[i])),dh,dh-hm,exact[i],a-best,
              max([sh[k] for k in ids] or [0]),len(ids),int(a==best),keep,dim,roles]
        if extra:
            for near in (inc[i],out[i]):
                vals.extend((len(near),max([alpha[t] for t in near] or [0]),
                             max([len((q&docs[t])-docs[i]) for t in near] or [0])))
        shared.append(vals)
    rows=[]
    for k,(i,j) in enumerate(loc):
        a,b=units[k]
        hits=sh[k]
        novel=len((q&a)-terms[i])
        tail=[j,b,hits,novel,hits/max(b,1),len(a&terms[i]),hits-shared[i][7],
              len((q&a)-terms[i]-units[k-1][0]) if j else novel]
        if extra:tail.extend([len(assoc[k]),max([alpha[t] for t in assoc[k]] or [0])])
        rows.append(shared[i]+tail)
    return np.asarray(rows,dtype=np.float32)

def light(c,q,extra=True):
    return features(index(c,extra),q,extra)
