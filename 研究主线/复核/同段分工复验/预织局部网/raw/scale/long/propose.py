"""Raw text, native states and next-token distribution only. No XML, reference, or questions."""
from pathlib import Path
import sys,json,re,hashlib,math,collections
import numpy as np
from tokenizers import Tokenizer
from bisect import bisect_left,bisect_right
def offline(event,args):
    if event.startswith('socket.'):raise RuntimeError('offline')
sys.addaudithook(offline)
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,r):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(r,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))
TAG=re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
HEAD=re.compile(r'^[ \t]*(?:(?:Hypothesis|Hypotheses)[ \t]*(?:\d+[a-z]?)?[ \t]*[\(.:]?[ \t]*)?\(?(H[ \t]*[1-9]\d?[a-f]?)\b[.:)\t ]*',re.I)
def words(s):return re.findall(r'\w+',s.lower())
def grams(ws):
    z=' '.join(ws);return [z[i:i+3]for i in range(len(z)-2)]
def dot(x,y,w):
    a,b=[{k:c*w.get(k,1.)for k,c in collections.Counter(v).items()}for v in (x,y)]
    norm=math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
    return sum(v*b.get(k,0)for k,v in a.items())/norm if norm else 0.
def textside(s,items,j,ids):
    ref=items[j];start=ref['label'][0];line=ref['line'][0]
    before=words(s[line:start])[-48:]
    groups={i:words(s[slice(*items[i]['body'])])for i in ids}
    n=len(ids)
    counts=collections.Counter(t for x in groups.values()for t in set(x))
    weight={t:1.+math.log((n+1)/(counts.get(t,0)+1))for t in set(before)|set(counts)}
    previous=[r['code']for r in items[:j]if 'body'not in r]
    last=previous[-1]if previous else None
    last_index=max((z for z,i in enumerate(ids)if items[i]['code']==last),default=-2)
    unused=next((i for i in ids if all(x['code']!=items[i]['code']for x in items[i+1:j])),None)
    out=[]
    for z,i in enumerate(ids):
        q=groups[i];a,b,c=dot(before,q,{}),dot(before,q,weight),dot(grams(before),grams(q),{})
        out.append(dict(near=i,first=-i,unseen=int(i==unused),following=int(z==last_index+1),word=a,idf=b,tri=c,mixed=(a+b+c)/3+.05*int(i==unused)))
    return out,len(before),[len(set(groups[i])&set(before))for i in ids]
def propose(root,tk,sm):
    s=(root/'input.txt').read_bytes().decode()
    assert sha(root/'input.txt')==root.name
    o=read(root/'output.json')
    ids=o['ids'];off=o['offsets'];n=len(ids)
    native=tk.encode(s,add_special_tokens=False)
    assert ids==native.ids and off==[list(a)for a in native.offsets]
    lo=[p[0]for p in off];hi=[p[1]for p in off]
    assert lo==sorted(lo)and hi==sorted(hi)
    def edges(a,b):
        first=bisect_right(hi,a)
        end=bisect_left(lo,b)
        assert first<end and off[first][1]>a and off[end-1][0]<b
        return [first,end]
    items=[]
    for hit in TAG.finditer(s):
        a,b=hit.span();l=s.rfind('\n',0,a)+1;e=s.find('\n',b)
        if e<0:e=len(s)
        stop=re.search(r'[!?。]|[.;](?=\s|$)',s[b:e])
        y=b+stop.end()if stop else e
        u,v=edges(a,b)
        row=dict(label=[a,b],code=hit[1],line=[l,e],name=[u,v],sentence=y,stops=[u-1,v-1,edges(a,y)[1]-1])
        head=HEAD.match(s[l:e])
        if head and l+head.start(1)==a and e>l+head.end()+8:
            row.update(body=[l+head.end(),e],tokens=edges(l+head.end(),e))
        items.append(row)
    sources=[i for i,r in enumerate(items)if 'body'in r]
    cache={}
    def cut(t):
        if t not in cache:
            if t<0:cache[t]=False
            else:cache[t]=tk.encode(s[:off[t][1]],add_special_tokens=False).ids==ids[:t+1]
        return cache[t]
    active=[]
    for j,r in enumerate(items):
        src=[i for i in sources if items[i]['line'][1]<=r['line'][0]and items[i]['tokens'][1]<=r['name'][0]]
        r['pool']=src
        r['causal']=[cut(t)for t in r['stops']]
        r['border']=[r['stops'][0]>=0 and off[r['stops'][0]][1]<=r['label'][0],off[r['stops'][1]][1]==r['label'][1],off[r['stops'][2]][1]==r['sentence']]
        if not src:continue
        r['text'],r['context'],r['shared']=textside(s,items,j,src)
        r['trace']=[{} for _ in range(3)]
        r['copy']=[int(items[i]['code']==r['code'])for i in src]
        r['next']=[dict(t=t,token=ids[t],top=o['best'][t-1],rank=o['rank'][t-1],logp=o['logp'][t-1])for t in range(*r['name'])if t>0]
        for z,t in enumerate(r['stops']):active.append((t,src,r['trace'][z]))
    T=np.array(sorted({x[0]for x in active}),dtype=int);index={int(t):i for i,t in enumerate(T)}
    if len(T):
        assert T.min()>=0
        with np.load(root/'observations.npz',allow_pickle=False)as f:
            for tag in ('12','end'):
                Q=f['q'+tag][T].astype('f8')
                K=f['k'+tag];qheads=Q.shape[1];kheads=K.shape[1];assert qheads%kheads==0
                result=np.zeros((len(T),n),dtype='f8')
                col=np.arange(n)
                for h in range(qheads):
                    kk=K[:,h//(qheads//kheads)].astype('f8').T
                    for u in range(0,len(T),64):
                        sel=slice(u,u+64);t=T[sel]
                        z=Q[sel,h]@kk;z/=math.sqrt(kk.shape[0])
                        z[col[None,:]>t[:,None]]=-np.inf
                        z-=z.max(1,keepdims=True);np.exp(z,out=z);z/=z.sum(1,keepdims=True)
                        result[sel]+=z/qheads
                assert np.allclose(result.sum(1),1.)
                del Q,K
                H=f['h'+tag]
                V={i:H[slice(*items[i]['tokens'])].mean(0,dtype='f8') for i in sources}
                for t,src,row in active:
                    a=result[index[t]]
                    v=H[t].astype('f8')
                    row['body'+tag]=[float(a[slice(*items[i]['tokens'])].mean())for i in src]
                    row['peak'+tag]=[float(a[slice(*items[i]['tokens'])].max())for i in src]
                    row['name'+tag]=[float(a[slice(*items[i]['name'])].mean())for i in src]
                    row['cos'+tag]=[float((v@V[i])/(np.linalg.norm(v)*np.linalg.norm(V[i])))for i in src]
                del H,result,V
    return dict(hash=root.name,tokenizer=sm,n=n,spans=items)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==1
    w=Path('tokenizer.json');tk=Tokenizer.from_file(str(w));tk.no_padding();tk.no_truncation()
    sm=sha(w)
    for p in sorted(Path('data').iterdir()):
        rec=propose(p,tk,sm)
        put(Path('out')/(p.name+'.json'),rec)
        print(p.name[:10],rec['n'],len(rec['spans']),flush=True)
