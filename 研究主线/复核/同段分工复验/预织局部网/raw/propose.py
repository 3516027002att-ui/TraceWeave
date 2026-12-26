"""No labels. Generate a score for every earlier span, in an empty work directory."""
from pathlib import Path
from collections import Counter
import numpy as np
import math,json,sys,re
assert __debug__
def pieces(s):
    last=0;spans=[]
    for m in re.finditer(r'\n|(?<=[.!?]) +|, while ',s+'\n'):
        if m.start()>last:spans.append([last,m.start()])
        last=m.end()
    return spans
def bags(rows):
    counts=list(map(Counter,rows))
    size=[math.sqrt(sum(t*t for t in v.values()))for v in counts]
    return np.array([[sum(t*counts[j][w]for w,t in a.items())/(size[i]*size[j]) if size[i]*size[j] else 0. for j in range(len(rows))]for i,a in enumerate(counts)])
def hcos(x,ix):
    y=np.stack([x[row].mean(0,dtype='f8') for row in ix])
    y/=np.linalg.norm(y,axis=1,keepdims=True)
    return y@y.T
def attention(q,k,alibi):
    n,h,d=q.shape
    out=np.zeros((n,n),dtype='f8')
    assert n==len(k) and h%k.shape[1]==0
    cols=np.arange(n)
    for head in range(h):
        kk=k[:,head//(h//k.shape[1])].astype('f8').T
        for i in range(0,n,96):
            sl=slice(i,min(n,i+96))
            a=q[sl,head].astype('f8')@kk/math.sqrt(d)
            if alibi:a+=cols[None,:]*2**(-(head+1)/2)
            a[cols[None,:]>cols[sl,None]]= -np.inf
            a-=a.max(1,keepdims=True)
            np.exp(a,out=a)
            a/=a.sum(1,keepdims=True)
            out[sl]+=a/h
    assert abs(out.sum(1)-1).max()<1e-10 and not np.triu(out,1).any()
    return out
def compute(text,data,path,alibi):
    spans=pieces(text)
    n=len(data['ids']);ids=np.array(data['ids'])
    loc=[[i for i,(a,b)in enumerate(data['offsets'])if a<r and b>l and b>a]for l,r in spans]
    duplicates=sorted(i for i,c in Counter(x for row in loc for x in row).items()if c>1)
    ix=[np.asarray([i for i in row if i not in duplicates],dtype=int)for row in loc]
    assert all(len(a) for a in ix)and all(a[-1]<b[0]for a,b in zip(ix,ix[1:]))
    table={'previous':np.eye(len(ix),k=-1),'word':bags([re.findall(r'\w+',text[a:b].lower())for a,b in spans]),'id':bags([ids[row]for row in ix])}
    cols=np.zeros((n,len(ix)))
    for j,row in enumerate(ix):cols[row,j]=1
    sizes=cols.sum(0)
    probability=np.r_[0.,np.exp(np.array(data['logp'],dtype='f8'))]
    guesses=np.r_[False,ids[1:]==np.array(data['best'][:-1])]
    assert len(probability)==len(guesses)==n
    words=[set(ids[row]) for row in ix]
    overlap=np.asarray([[t in bag for bag in words]for t in ids],dtype='f8')
    for name,weight in [('copy',np.ones(n)),('predicted',guesses),('confidence',probability)]:
        table[name]=(cols.T@(weight[:,None]*overlap))/sizes[:,None]
    with np.load(path,allow_pickle=False)as arr:
        table['input']=hcos(arr['h0'],ix)
        for tag in ('12','end'):
            table['mean'+tag]=hcos(arr['h'+tag],ix)
            a=attention(arr['q'+tag],arr['k'+tag],alibi)
            source=a@cols
            table['mass'+tag]=(cols.T@source)/sizes[:,None]
            table['density'+tag]=table['mass'+tag]/sizes[None,:]
            before=np.vstack([np.zeros(len(sizes)),source[:-1]])/sizes[None,:]
            for prefix,w in [('prior',np.r_[0.,np.ones(n-1)]),('weighted',probability)]:
                weights=cols*w[:,None]
                denom=weights.sum(0)[:,None]
                table[prefix+tag]=np.divide(weights.T@before,denom,out=np.zeros((len(ix),len(ix))),where=denom>0)
            del a
    assert len(table)==17 and all(np.isfinite(x).all() for x in table.values())
    return dict(spans=spans,excluded=duplicates,used=[v.tolist()for v in ix],
                scores={k:[r[:j].tolist()for j,r in enumerate(y)]for k,y in table.items()})
if __name__=='__main__':
    assert sys.argv[1:] in (['0'],['1'])
    scores=compute(Path('input.txt').read_bytes().decode('utf8'),json.loads(Path('output.json').read_bytes()),Path('observations.npz'),sys.argv[1]=='1')
    with open('scores.json','x',encoding='utf8')as f:json.dump(scores,f,allow_nan=False)
