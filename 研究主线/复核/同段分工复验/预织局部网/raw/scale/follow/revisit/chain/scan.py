"""Blind scan of printed rows and comparisons. No XML or target addresses. Offline."""
import re,json,sys,hashlib,math
from pathlib import Path
from bisect import bisect_right,bisect_left
import numpy as np
from tokenizers import Tokenizer
def audit(event,args):
    if event.startswith('socket.'):raise RuntimeError('offline')
sys.addaudithook(audit)
CMP=re.compile(r'(?i)\b(?:higher|lower|stronger|weaker|larger|smaller|fewer|greater|more|less|better|worse|faster|slower|longer|shorter|steeper|shallower|wider|narrower|largely|higher-performing|outperform(?:s|ed|ing)?|exceed(?:s|ed|ing)?)\b')
USE=re.compile(r'(?i)\b(?:hence|thus|therefore|consequently|accordingly|as a result|this suggests|implies|suggesting)\b')
SPLIT=re.compile(r'(?i)(?:[?!]|\.(?=\s|$)|\n)')
AFTER=re.compile(r'(?i)\bthan\b|;|；')
NUM=re.compile(r'[−+\-]?\s*(?:\d+(?:\.\d+)?|\.\d+)(?:[*]+)?')
PATH=re.compile(r'\s*(?:→|[-=]+>|⇒|➔)\s*')
WORDS=re.compile(r'(?i)\b[A-Za-z]+(?:-[a-z]+)*\b')
def terms(x):
    return set(WORDS.findall(x.casefold()))
def rows(s):
    group=None;table=-1;data=[]
    for line in re.finditer(r'[^\n]+',s):
        raw=line[0]
        if '\t'not in raw:group=None;continue
        cols=[(m[0],line.start()+m.start(),line.start()+m.end())for m in re.finditer(r'[^\t]+',raw)]
        if len(cols)==2 and not any(NUM.fullmatch(x[0])for x in cols):
            group=cols[0][0].strip()
            continue
        path=next((i for i,x in enumerate(cols)if PATH.search(x[0])),None)
        num=next((i for i,x in enumerate(cols)if NUM.fullmatch(x[0])),None)
        if num is None and len(cols)>2:
            group=None;table+=1
        if num is None:continue
        row=dict(line=list(line.span()),table=table,group=group,num=list(cols[num][1:]),value=cols[num][0],
                 code=cols[0][0],path=list(cols[path][1:]) if path is not None else list(line.span()),
                 pieces=PATH.split(cols[path][0].casefold())if path is not None else [])
        data.append(row)
    return data
def markers(s):
    m=[]
    left=0
    for stop in list(SPLIT.finditer(s)):
        right=stop.end()
        if not s[left:right].strip() or '\t'in s[left:right]:
            left=right;continue
        a=left
        while a<right and s[a].isspace():a+=1
        for typ,reg in [('compare',CMP),('bridge',USE)]:
            for hit in reg.finditer(s,a,right):
                nxt=next((x.start()for x in CMP.finditer(s,hit.end(),right)),right)
                sep=AFTER.search(s,hit.end(),right)
                b=min(nxt,sep.start()if sep else right)
                while b>hit.end()and s[b-1].isspace():b-=1
                m.append(dict(kind=typ,anchor=list(hit.span()),raw=hit[0],sentence=[a,right],
                              intervals={'word':[a,hit.end()],'part':[hit.start(),b],'sentence':[a,right]}))
        left=right
    return sorted(m,key=lambda v:v['anchor'])
def density(path,steps,key):
    with np.load(path,allow_pickle=False)as data:q,k=data['q'+key],data['k'+key]
    n,H,d=q.shape;heads=k.shape[1];assert H%heads==0 and k.shape==(n,heads,d)
    t=np.array(steps);ix=np.arange(n)
    z=np.zeros((len(t),n),dtype=np.float64)
    for i in range(H):
        w=q[t,i].astype('f8')@k[:,i//(H//heads)].astype('f8').T
        w*=d**-.5;w[ix[None,:]>t[:,None]]=-np.inf
        w-=w.max(1,keepdims=True)
        np.exp(w,out=w)
        z+=w/w.sum(1,keepdims=True)/H
    assert np.allclose(z.sum(axis=1),1.)
    return dict(zip(steps,z,strict=True))
def score(raw,rows,mark,output,tk,file):
    x=tk.encode(raw,add_special_tokens=False)
    assert x.ids==output['ids']and x.offsets==[tuple(p)for p in output['offsets']]
    lo,hi=zip(*x.offsets)
    assert sorted(lo)==list(lo) and sorted(hi)==list(hi)
    def tok(v):
        a,b=v
        i,j=bisect_right(hi,a),bisect_left(lo,b)
        assert i<j
        return i,j
    seen={}
    for r in rows:
        for f in ['line','num','path']:r[f+'_tok']=list(tok(r[f]))
        i,j=r['path_tok']
        r['mean_nll']=-sum(output['logp'][i-1:j-1])/(j-i) if i else None
    for m in mark:
        m['read']={}
        for phase,(a,b)in m['intervals'].items():
            t=tok([a,b])[1]-1
            if b not in seen:
                seen[b]=hi[t]==b and tk.encode(raw[:b],add_special_tokens=False).ids==x.ids[:t+1]
            m['read'][phase]=dict(t=t,aligned=seen[b],pool=[i for i,r in enumerate(rows)if r['line_tok'][1]<=t and r['line'][1]<=m['sentence'][0]])
        u,v=tok(m['anchor'])
        m['prob']=[dict(token=x.ids[j],span=list(x.offsets[j]),p=math.exp(output['logp'][j-1]),top=output['best'][j-1],rank=output['rank'][j-1])for j in range(max(1,u),v)]
    steps=sorted(set(i['t']for m in mark for i in m['read'].values()if i['aligned']and i['pool']))
    d={f:density(file,steps,f)for f in ('12','end')}if steps else {}
    for m in mark:
        for phase,v in m['read'].items():
            v['scores']=[]
            if not v['aligned']:continue
            a,b=m['intervals'][phase]
            words=terms(raw[a:b])
            for i in v['pool']:
                r=rows[i];s=terms(raw[slice(*r['path'])]);p=r['pieces']
                hit=int(len(p)>=2 and terms(p[0])<=words and terms(p[-1])<=words and bool(terms(p[0])) and bool(terms(p[-1])))
                sc=dict(overlap=len(s&words)/max(1,len(s|words)),ends=hit,output=r['mean_nll'],recent=i)
                for f,att in d.items():
                    for k in ('path','num'):
                        z=att[v['t']][slice(*r[k+'_tok'])]
                        sc[k+f]=float(z.mean())
                v['scores'].append([i,sc])
    return dict(rows=rows,marks=mark)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==[]
    s=Path('input.txt').read_bytes().decode('utf8')
    tk=Tokenizer.from_file('tokenizer.json');tk.no_truncation();tk.no_padding()
    d=score(s,rows(s),markers(s),json.loads(Path('output.json').read_bytes()),tk,Path('observations.npz'))
    with Path('out/scores.json').open('x',encoding='utf8',newline='\n')as u:json.dump(d,u,ensure_ascii=False,allow_nan=False,indent=1)
    print(len(d['rows']),len(d['marks']))
