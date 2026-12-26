"""Compare target-conditioned retrieval and local status probes + typed graph lookup.
The test unit is a base world, with four paired variants. No human labelers.
"""
from __future__ import annotations
from collections import defaultdict
import json
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize, cross_entropy
from features import OUT,CACHE,LAYERS
from worlds import generate, digest, SPLITS
from dataclasses import dataclass

def proof_metrics(rows,chosen):
    y=np.array([r.proof for r in rows])
    exact=(chosen==y).all(axis=1)
    halls=np.array([r.objects[j]==r.answer[1] for r,j in zip(rows,chosen[:,1])])
    res={'team':float((chosen[:,0]==y[:,0]).mean()),'rule':float((chosen[:,1]==y[:,1]).mean()),
        'hall_value':float(halls.mean()),'chain':float(exact.mean())}
    if rows[0].variant=='base' and len(rows)>=4 and rows[1].variant=='team':
        assert all(len({r.group for r in rows[i:i+4]})==1 for i in range(0,len(rows),4))
        paired=exact.reshape(-1,4)
        res.update(base=float(paired[:,0].mean()),team_pair=float((paired[:,0]&paired[:,1]).mean()),
                   rule_pair=float((paired[:,0]&paired[:,2]).mean()),all_four=float(paired.all(1).mean()))
    return res

class Dataset:
    def __init__(self,rows):
        self.rows=rows
        self.idx=defaultdict(list)
        maxn=max(r.n for r in rows)
        n=len(rows)
        self.M=4*maxn
        self.pairs=np.zeros((n,2*maxn,2),dtype=np.int32)
        self.route=np.zeros((n,2),dtype=np.int32)
        self.length=np.array([2*r.n for r in rows])
        self.y=np.array([r.proof for r in rows])
        self.status=np.zeros((n,self.M),np.float32)
        self.type=np.full((n,self.M),-1,dtype=np.int32)
        for i,r in enumerate(rows):
            self.idx[r.split].append(i)
            self.status[i,:4*r.n]=r.truth
            self.type[i,:4*r.n]=r.kinds
            # Use only the public parser's fields, never the gold proof or status, in this index.
            keys=[r.target]+[k for k in sorted(set(r.subjects)) if k!=r.target]
            ids=[[j for j,v in enumerate(r.subjects) if v==key] for key in keys]
            assert all(len(pair)==2 for pair in ids) and len(ids)==2*r.n
            self.pairs[i,:2*r.n]=ids
            self.route[i]=[keys.index(r.objects[j]) for j in ids[0]]
        self.idx={k:np.array(v) for k,v in self.idx.items()}
        self.active=np.arange(self.M//2)[None,:]<self.length[:,None]
        self.mapped=np.arange(n)[:,None]
        self.valid=self.type>=0
        self.gold=(self.status[self.mapped,self.pairs[:,:,1]]>0).astype(int)
    def splits(self,chosen,extra=None):
        out={}
        for split,ix in self.idx.items():
            if split=='train':continue
            out[split]=proof_metrics([self.rows[i] for i in ix],chosen[ix])
            if extra:
                out[split].update({k:float(v[ix].mean()) for k,v in extra.items()})
        return out
    def execute(self,scores,details=False):
        # Select the higher-confidence of two candidates for each key. Ties go to first mention.
        k=np.arange(len(self.rows))
        paired=scores[k[:,None,None],self.pairs]
        picks=(paired[:,:,1]>paired[:,:,0]).astype(int)
        selected=self.pairs[self.mapped,np.arange(self.M//2)[None,:],picks]
        route_index=self.route[k,picks[:,0]]
        chosen=np.stack((selected[:,0],selected[k,route_index]),axis=1)
        hit=(picks==self.gold)&self.active
        extra={'edge':hit.sum(1)/self.length,'graph':(hit.sum(1)==self.length),
               'tie':((paired[:,:,0]==paired[:,:,1])&self.active).sum(1)/self.length,
               'status':(((scores>0)==self.status)&self.valid).sum(1)/(self.length*2)}
        if details:return chosen,extra
        return self.splits(chosen,extra)
    def direct(self,scores):
        return self.splits(np.where(self.type[:,None,:]==np.arange(2)[None,:,None],scores,-np.inf).argmax(2))

def surface(ds):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import RidgeClassifier
    train=ds.idx['train']
    count=sum(4*ds.rows[i].n for i in train)
    assert np.array_equal(train,np.arange(len(train)))
    parts=[sentence.split('，')[1] for r in ds.rows for sentence in r.text.split('。')[:-1]]
    v=CountVectorizer(analyzer='char',ngram_range=(1,3),binary=True)
    X=v.fit(parts[:count]).transform(parts)
    clf=RidgeClassifier(alpha=1.).fit(X[:count],ds.status[ds.valid][:count])
    scores=np.zeros_like(ds.status)
    scores[ds.valid]=clf.decision_function(X)
    return {'trained_char_1_3':ds.execute(scores),
            'first_mention':ds.execute(np.zeros_like(ds.status)),'features':X.shape[1]}

def fit_ridge(ds,h,device='cuda',alpha=1.0):
    # Train only on individual sentence ends. No access to question or identity fields via the head.
    ix=ds.idx['train']
    x=h[:,:-2]
    xx=x[ix][torch.tensor(ds.valid[ix],device=device)]
    yy=torch.tensor(ds.status[ix][ds.valid[ix]],device=device)*2-1
    mu=xx.mean(0)
    z=xx-mu
    scale=z.square().sum(1).mean().sqrt().clamp_min(1e-6)
    z=z/scale
    gram=z.T@z
    gram.diagonal().add_(alpha)
    weight=torch.linalg.solve(gram,z.T@yy)/scale
    bias=-mu@weight
    return (x@weight+bias).cpu().numpy(),weight,bias

def fit_bilinear(ds,h,seed=23,rank=8,steps=125):
    """One low-rank query sentence ranker per hop. No entity join provided."""
    torch.manual_seed(seed)
    device=h.device
    index=torch.tensor(ds.idx['train'],device=device)
    d=h.size(-1)
    idx=ds.idx['train']
    mu=h[index,:-2][torch.tensor(ds.valid[idx],device=device)].mean(0)
    keys=normalize(h[:,:-2]-mu,dim=-1)*d**0.5
    q=h[:,-2:].flatten(1)
    q=normalize(q-q[index].mean(0),dim=-1)*(2*d)**.5
    types=torch.tensor(ds.type,device=device)
    mask=types[:,None,:]!=torch.arange(2,device=device)[None,:,None]
    goal=torch.tensor(ds.y,device=device)
    key=nn.Linear(d,rank*2).to(device)
    query=nn.Linear(2*d,rank*2).to(device)
    opt=torch.optim.AdamW([*key.parameters(),*query.parameters()],lr=0.002,weight_decay=0.01)
    def logits(z):
        k=key(keys[z]).reshape(len(z),ds.M,2,rank)
        a=query(q[z]).reshape(len(z),2,rank)
        return torch.einsum('blhr,bhr->bhl',k,a).masked_fill(mask[z],-1e6)/rank**.5
    for _ in range(steps):
        z=index[torch.randint(len(index),(96,),device=device)]
        loss=cross_entropy(logits(z).flatten(0,1),goal[z].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        out=logits(torch.arange(len(h),device=device)).cpu().numpy()
    return out,sum(p.numel() for m in (key,query) for p in m.parameters())

def cosine(h):
    s=(normalize(h[:,:-2],dim=-1)*normalize(h[:,-1:],dim=-1)).sum(-1)
    return s[:,None,:].cpu().numpy()
def summarize(res):
    return '  '.join(f'{k} {v["chain"]*100:.1f}/{v.get("graph",0)*100:.1f}' for k,v in res.items())

def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    ds=Dataset(generate())
    baselines=surface(ds)
    print('word',summarize(baselines['trained_char_1_3']))
    print('first',summarize(baselines['first_mention']))
    res={'data_hash':digest(ds.rows),'config':{'alpha':1.,'rank':8,'steps':125,'seed':23,'train_worlds':512,
        'test_groups_per_split':96,'description':'two candidate statements per key, one confirmed. ties: first.'},
        'surface':baselines}
    for a in ('tiny','mac','dec'):
        arr=np.load(CACHE/f'{a}.npy',mmap_mode='r')
        meta=json.loads((OUT/f'{a}_features.json').read_text(encoding='utf8'))
        assert meta['data_hash']==res['data_hash'] and meta['layers']==LAYERS[a]
        res[a]={}
        for i,l in enumerate(LAYERS[a]):
            h=torch.from_numpy(np.array(arr[i])).to(device='cuda',dtype=torch.float32)
            s,w,b=fit_ridge(ds,h)
            q,npar=fit_bilinear(ds,h)
            assert np.isfinite(s).all() and np.isfinite(q).all()
            stats={'params_head':w.numel()+1,'params_bilinear':npar,'cosine':ds.direct(cosine(h)),
                'bilinear':ds.direct(q),'local_join':ds.execute(s)}
            res[a][str(l)]=stats
            print(a,l,'local',summarize(stats['local_join']),'direct',round(stats['bilinear']['both']['chain'],3),flush=True)
            np.savez(CACHE/f'{a}_{l}.npz',w=w.cpu().numpy(),b=b.item(),scores=s,direct=q)
            del h,s,w,b,q
        (OUT/'readouts.json').write_text(json.dumps(res,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':
    main()
