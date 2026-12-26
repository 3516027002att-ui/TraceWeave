"""Blind readout of a raw stream. No XML, study questions, reference addresses or diagrams."""
from pathlib import Path
import sys,re,json,hashlib,collections,math
from tokenizers import Tokenizer
import numpy as np
def audit(event,args):
    if event.startswith('socket.'):raise RuntimeError('offline')
sys.addaudithook(audit)
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,v):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(v,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))
ID=re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b(?![-‐–]\d|\([a-f]\d?\))')
WORD=re.compile(r'(?i)\b(?:support(?:s|ed|ing)?|reject(?:s|ed|ing|ion)?|confirm(?:s|ed|ing|ation)?|accept(?:s|ed|ing|ance)?|validat(?:e|ed|es|ing|ion)|unsupported|unconfirmed|pass(?:es|ed)?\s+the\s+test)\b')
NEG=re.compile(r"(?i)\b(?:no|not|fail(?:ed|s|ure|ing)?|cannot|without|neither|lack(?:s|ed)?)\b|n['’]t\b")
LIMIT=re.compile(r'(?i)\b(?:partly|partial(?:ly)?|in part)\b')
SENT=re.compile(r'[\n!?。]|\.(?!\d)(?=\s|$)')
FLIP=re.compile(r'(?i)\b(?:but|yet|however|whereas|while|conversely|although|except|instead|nevertheless|contrast|contrary)\b')
JOIN=re.compile(r'(?i)^(?:\s|[,、&()]|\b(?:and|or)\b)+$')
LINK=re.compile(r"(?i)\b(?:hypothes[ie]s|our|the|this|these|following|research|proposed|for|of|to|that|which|are|is|were|was|thus|also|thereby|hence|have|had|been|has|did|do|does|could|can|not|no|fully|full|strong|received|receive|found|as|failed|failing|empirically|statistically|therefore|both|provide[ds]?|evidence|and)\b")
EPS=1e-8
def find(s):
    mentions=[];cues=[]
    for line in re.finditer(r'[^\n]+',s):
        a,b=line.span();l0=len(mentions);p0=len(cues)
        for h in ID.finditer(s,a,b):
            mentions.append(dict(h=h[1],span=list(h.span()),line=[a,b]))
        if l0==len(mentions):continue
        pos=a
        for hit in WORD.finditer(s,a,b):
            l,r=hit.span()
            pp=max([pos]+[m.end() for pat in (SENT,FLIP,re.compile(r'[;:]'))for m in pat.finditer(s,pos,l)])
            toks=list(re.finditer(r"[\w'’]+",s[pp:l]))
            p=pp+(toks[-6].start()if len(toks)>6 else 0)
            neg=list(NEG.finditer(s,p,l));limit=list(LIMIT.finditer(s,p,l))
            v=hit[0].lower();minus=v.startswith(('reject','unsupported','unconfirmed'))
            sign=None if limit or (neg and minus)else -1 if minus or neg else 1
            cues.append(dict(span=[l,r],neg=[list(m.span())for m in neg],qual=[list(m.span())for m in limit],y=sign))
            pos=r
        ids=[j for j in range(p0,len(cues))if cues[j]['y']is not None]
        for i in range(l0,len(mentions)):
            x=y=i
            def chain(u,v):
                return JOIN.fullmatch(s[mentions[u]['span'][1]:mentions[v]['span'][0]])is not None
            while x>l0 and chain(x-1,x):x-=1
            while y+1<len(mentions)and chain(y,y+1):y+=1
            mentions[i].update(chain=[mentions[x]['span'][0],mentions[y]['span'][1]],choices=ids)
    return mentions,cues
def between(a,b):
    return (a[1],b[0])if a[1]<=b[0]else(b[1],a[0])
def form(s,m,c):
    aa,bb=between(m['span'],c['span'])
    u,v=between(m['chain'],c['span'])
    assert aa<=bb and u<=v
    t=s[u:v];sen=len(SENT.findall(t));turn=len(FLIP.findall(t))
    clash=len(ID.findall(t))+len(WORD.findall(t))
    other=len(re.findall(r'\w+',LINK.sub(' ',t)))
    semi=t.count(';')
    direct=not(sen or turn or semi or clash or other)and len(t)<100
    return [bb-aa,len(SENT.findall(s[aa:bb])),v-u,int(not direct),sen,turn,semi,clash,other]
def tokens(s,off,x):
    a,b=x
    inds=[i for i,(u,v)in enumerate(off)if u<v and u<b and v>a]
    assert inds and inds==list(range(inds[0],inds[-1]+1))
    return [inds[0],inds[-1]+1]
def enrich(s,tk,o,M,C):
    off=o['offsets'];ids=o['ids']
    encoded=tk.encode(s,add_special_tokens=False)
    assert ids==encoded.ids and off==[list(x)for x in encoded.offsets]
    summary={}
    def native(t):
        if t not in summary:
            z=off[t][1]
            summary[t]=tk.encode(s[:z],add_special_tokens=False).ids==ids[:t+1]
        return summary[t]
    for z in [*M,*C]:
        z['tokens']=tokens(s,off,z['span']);x,y=z['tokens']
        z['prefix']=native(y-1)
        z['exact']=[off[x][0]==z['span'][0],off[y-1][1]==z['span'][1]]
        z['neg_tokens']=[tokens(s,off,w)for w in z.get('neg',[])]
        z['native']=[[t,o['best'][t-1],ids[t],o['rank'][t-1],o['logp'][t-1]]for t in range(x,y)if t>0]
    P=[]
    for i,m in enumerate(M):
        for j in m['choices']:
            c=C[j]
            first,last=(m,c)if m['span'][0]<c['span'][0]else(c,m)
            u,v=first['tokens'];t=last['tokens'][1]-1
            ok=v<=last['tokens'][0]and last['prefix']and first['prefix']
            P.append(dict(i=i,j=j,query=t,source=[u,v],visible=ok,meta=form(s,m,c),late_id=last is m))
    return P
def attention(path,P,bloom,stage):
    targets=sorted({w['query']for w in P if w['visible']})
    for row in P:row['a'+stage]=None
    if not targets:return
    with np.load(path,allow_pickle=False)as data:
        q=data['q'+stage];k=data['k'+stage]
    n,H,d=q.shape;hk=k.shape[1];assert H%hk==0 and k.shape==(n,hk,d)
    idx=np.arange(n)
    for a in range(0,len(targets),48):
        t=np.array(targets[a:a+48]);values=np.zeros((len(t),n),'f8')
        for h in range(H):
            w=q[t,h].astype('f8')@k[:,h//(H//hk)].astype('f8').T
            w*=d**-.5
            if bloom:
                assert H==16
                w+=idx*2**(-(h+1)/2)
            w[idx[None,:]>t[:,None]]=-np.inf
            w-=w.max(1,keepdims=True);np.exp(w,out=w)
            w/=w.sum(1,keepdims=True)
            values+=w/H
        assert np.allclose(values.sum(axis=1),1)
        pos={int(t0):i for i,t0 in enumerate(t)}
        for row in P:
            if row['visible']and row['query']in pos:
                u,v=row['source']
                row['a'+stage]=float(values[pos[row['query']],u:v].mean())
    assert all((row['a'+stage]is not None)==row['visible']for row in P)
def decide(M,C,P):
    by=collections.defaultdict(list);line=collections.defaultdict(list)
    for j,w in enumerate(P):
        i=w['i'];by[i].append(j);line[(M[i]['h'],M[i]['line'][0])].append(j)
    for i,m in enumerate(M):
        ids=by[i];allids=line[(m['h'],m['line'][0])]
        picks=m['picks']={}
        def pick(key,L,score):
            if not L:picks[key]=None;return
            y={j:score(P[j])for j in L}
            b=min(y.values())
            winners=[j for j,v in y.items()if v[:-1]==b[:-1]and v[-1]-b[-1]<=EPS]
            if len(winners)>1 and len(set(P[j]['j']for j in winners))==1:winners=winners[:1]
            picks[key]=winners[0]if len(winners)==1 else None
        pick('near',ids,lambda w:[w['meta'][0]])
        pick('sentence',ids,lambda w:[w['meta'][1],w['meta'][0]])
        pick('list',ids,lambda w:[w['meta'][4],w['meta'][2]])
        for key,L in [('syntax',ids),('later',allids)]:
            pick(key,L,lambda w:w['meta'][3:]+[w['meta'][2],w['meta'][0]])
        for tag in ('12','end'):
            good=[j for j in ids if P[j]['visible']]
            broader=[j for j in allids if P[j]['visible']]
            pick('pure'+tag,good,lambda w:[-w['a'+tag]])
            pick('local'+tag,good,lambda w:w['meta'][3:]+[-w['a'+tag]])
            pick('joint'+tag,broader,lambda w:w['meta'][3:]+[-w['a'+tag]])
def process(path,tk,bloom):
    s=(path/'input.txt').read_bytes().decode();assert sha(path/'input.txt')==path.name
    o=read(path/'output.json')
    M,C=find(s)
    P=enrich(s,tk,o,M,C)
    for stage in ('12','end'):attention(path/'observations.npz',P,bloom,stage)
    decide(M,C,P)
    return dict(sha=path.name,n=len(o['ids']),mentions=M,cues=C,pairs=P)
def tests():
    cases=[('There is no evidence to support H1.',[-1]),('H2 is not rejected.',[None]),
        ('H2a is partially supported.',[None]),('We support H4b and reject H4a.',[1,-1]),
        ('H5 and H8 have received full support. H6 and H7 have not received support.',[1,1,-1,-1]),
        ('The results support hypotheses H1, H2, H3 and H4, while failing to validate H5 and H6.',[1,1,1,1,-1,-1]),
        ('H1(a1) and H2-1. H3 was rejected.',[-1])]
    for s,ys in cases:
        M,C=find(s)
        P=[dict(i=i,j=j,visible=False,meta=form(s,m,C[j]))for i,m in enumerate(M)for j in m['choices']]
        decide(M,C,P)
        out=[None if m['picks']['later']is None else C[P[m['picks']['later']]['j']]['y']for m in M]
        assert out==ys,(s,out,ys)
    print('selftest',len(cases))
if __name__=='__main__':
    if sys.argv[1:] == ['test']:tests()
    else:
        assert __debug__ and sys.argv[1:]in (['standard'],['bloom'])
        tk=Tokenizer.from_file('tokenizer.json');tk.no_padding();tk.no_truncation()
        for src in sorted(Path('data').iterdir()):
            ans=process(src,tk,sys.argv[1]=='bloom')
            put(Path('out')/(src.name+'.json'),ans)
            print(src.name[:11],ans['n'],len(ans['mentions']),len(ans['pairs']),flush=True)
