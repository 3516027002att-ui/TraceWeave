"""Independently verify the explicit pair, four counterfactuals and all proposed scores."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
from pathlib import Path
from itertools import product
import argparse, json, re
import numpy as np
from make import HERE,S,R,I,build,PREFIX
from runner import Tree,folder,sha,base,Tokenizer
EPS=1e-4
def read(p):return json.loads(p.read_bytes())
def verify(name):
    for f,h in read(HERE/name)['files'].items():assert sha(HERE/f)==h,f
def only(s,words):
    [i]=[i for i,w in enumerate(words) if w in s]
    return i
def parse(row,other=None):
    raw=row['body']
    assert raw.startswith(PREFIX)
    clauses=raw[len(PREFIX):].split('In ')[1:]
    assert len(clauses)==2
    states=[]; active=[]
    for h,x in enumerate(clauses):
        name,earn,*att=x.strip().split('. ')
        s=only(name,S);r=only(name,R)
        assert name.endswith('ranked '+R[r])
        ordered=sorted(range(2),key=lambda t:earn.index(I[t]))
        a=only(earn,[u+' was the leading contributor' for u in I])
        assert I[1-a]+' was the second-largest contributor' in earn
        rev=ordered.index(a)
        u=0;form='none'
        if att:
            t=' '.join(att)
            assert 'the leading industry was' in t and 'the reason for this state’s rank in personal income growth' in t
            if len(att)==1:
                form='direct';assert t.startswith('The report states that')
                u=-1 if ' was not ' in t else 1
            else:
                assert len(att)==2 and att[0].startswith('A reviewer proposed') and att[1].startswith('The report ')
                form='review';u=[1,-1][only(att[1],['accepted','rejected'])]
            active.append((h,u,int(form=='review')))
        states.append((s,r,a,rev))
        if other is not None:
            assert other['id']==row['id'] and not other['error']
            z=other['states'][h]
            assert (z['order'],z['att'],z['form'])==(rev,u,form)
            for col,word in zip(['state','rank','first','second'],[S[s],R[r],I[a],I[1-a]]):
                l,b,w=z[col];assert raw[l:b]==w==word
                assert raw.index(x)<=l<b<=raw.index(x)+len(x)
    (s,r,i,x),(t,p,j,y)=states
    assert s+t==r+p==1 and 0<=s<=1
    [(h,u,w)]=active
    _,rank,lead,rev=states[h]
    target=np.zeros((3,2,4),int)
    for n,pr in enumerate(row['prompts']):
        assert pr.startswith(raw+'\n')
        q=pr[len(raw)+1:]
        lab=only(q,['explicitly affirm','explicitly reject'])
        qr=only(q,R);qi=only(q,I)
        assert n==lab*4+2*qr+qi
        for l,f in enumerate((lead,lead^rev,lead^rev^1)):
            target[l,lab,2*qr+qi]=int(lab==(u<0) and (qr,qi)==(rank,f))
    assert len(row['prompts'])==8 and np.all(target.sum(axis=(1,2))==1)
    if other is not None:
        for a,k in zip(target,('answers','earliest','latest')):assert a.flatten().tolist()==other[k]
    return (s,r,i,j,x,y,w),h,u,target
def data(use_other=True):
    verify('运行前.json')
    assert build()==(HERE/'inputs.json').read_bytes()
    rows=read(HERE/'inputs.json')
    if use_other:
        verify('文字封存.json');aux=read(HERE/'文字/parsed.json');assert len(aux)==len(rows)
    ans=[];labels=[];active=[];catalog={}
    for ix,row in enumerate(rows):
        label,h,u,gold=parse(row,aux[ix] if use_other else None)
        labels.append(label);ans.append(gold);active.append(h)
        assert (label,h,u) not in catalog
        catalog[label,h,u]=ix
    assert len(catalog)==512
    batches=[]
    for f in product(range(2),repeat=7):
        batches.append([catalog[f,h,u] for h,u in product(range(2),(-1,1))])
    assert np.array_equal(batches,np.arange(512).reshape(128,4))
    return rows,np.array(ans),np.array(labels),np.array(active)

def load(k,rows):
    root=HERE/'执行'/k;path=folder(k)
    tok=Tokenizer.from_file(str(path/'tokenizer.json'))
    en=lambda s:tok.encode(s,add_special_tokens=False).ids
    expected=dict(key=k,revision=base.FOLDERS[k],weight=base.HASH[k],script=sha(HERE/'runner.py'),
            input=sha(HERE/'inputs.json'),core=sha(HERE.parent/'four_readers.py'),
            tokenizer=sha(path/'tokenizer.json'),config=sha(path/'config.json'))
    assert len(list(root.glob('*.json')))==len(list(root.glob('*.npz')))==128
    layers=[0,1,16,32] if k=='smol' else [0,1,12,24]
    diag={str(l):[] for l in layers};answer=[];info=[]
    for g in range(128):
        p=root/f'{g:03}';obj=read(p.with_suffix('.json'));m=obj['meta']
        assert all(m[t]==v for t,v in expected.items())
        assert m['g']==p.name and m['arrays']==sha(p.with_suffix('.npz'))
        part=rows[4*g:4*g+4];tr=Tree(tok,part,k)
        assert m['obs']==tr.observe and m['output_ids']==tr.ids[tr.observe].tolist()
        assert m['output_pos']==tr.pos[tr.observe].tolist()
        assert m['count']==len(tr.ids) and m['positions']==len(tr.targets)==32
        assert m['layers']==layers and m['available']>=1600 and m['peak']<=550*2**20
        assert len(obj['answers'])==32 and m['raw']==sum(z['length'] for z in obj['answers'])
        for j,v in enumerate(obj['answers']):
            r=part[j//8];q=r['prompts'][j%8];ids=en(q)
            assert tok.decode(ids,skip_special_tokens=False)==q
            assert v['row']==r['id'] and v['col']==j%8 and v['length']==len(ids)
            for w,tail,logp in zip((' No',' Yes'),v['ids'],v['logp'],strict=True):
                assert en(q+w)==ids+tail
                assert len(tail)==len(logp)>0 and all(np.isfinite(x) and x<=0 for x in logp)
            d=sum(v['logp'][1])-sum(v['logp'][0])
            assert v['difference']==d
            answer.append(d)
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as pack:
            assert pack.files==list(diag)
            for l in diag:
                v=pack[l];assert list(v.shape)==m['shape'] and v.dtype==np.float32 and np.isfinite(v).all()
                assert v.shape==(36,960 if k=='smol' else 1024)
                a=v.reshape(2,2,9,-1)[:,:,1:].astype(float)
                u=a[:,1]-a[:,0]
                diag[l].append(np.einsum('ijk,ijk->ij',u,u).reshape(2,2,4))
        info.append({t:m[t] for t in ['available','peak','weight_bytes','raw','count','seconds']})
    a=np.asarray(answer).reshape(512,2,4)
    s=a.reshape(128,2,2,2,4)
    diag['score']=(s[:,:,1]-s[:,:,0])*np.array([1,-1])[None,None,:,None]
    return a,{l:np.asarray(v).transpose(0,2,1,3) for l,v in diag.items()},info
def direct(a,gold,groups,h):
    # [row,question,pair]
    ref=gold[:,0]
    right=(2*ref-1)*a>EPS
    assert ref.shape==right.shape
    j=ref.sum(axis=1).argmax(axis=1)
    same=np.arange(4)[None,:]==j[:,None]
    next_one=np.arange(4)[None,:]==(j[:,None]^1)
    absent=~(same|next_one)
    assert (groups[:,1]^h==j//2).all()
    def scoped(sel):
        hits=right.transpose(0,2,1)[sel]
        return dict(items=hits.size,correct=int(hits.sum()),both=int(hits.all(axis=1).sum()))
    return dict(correct=int(right.sum()),complete=int(right.all(axis=(1,2)).sum()),
        yes=int((a>EPS).sum()),no=int((a< -EPS).sum()),unresolved=int((abs(a)<=EPS).sum()),
        by_question=right.sum(axis=(0,2)).tolist(),true_pair=scoped(same),secondary=scoped(next_one),silent=scoped(absent))
def patterns():
    return np.array(list(product(range(2),repeat=7)))
def summary(hits,meta,include):
    assert hits.shape==(len(meta),2)
    passed={};unordered={};flip={}
    for idx,(s,r,i,j,x,y,w) in enumerate(meta):
        if not include[idx]:continue
        passed.setdefault((s,r,i,j),[]).append(hits[idx].all())
        unordered.setdefault((r^s,i if not s else j,j if not s else i),[]).append(hits[idx].all())
        # Absolute order of the mentions of the industries is fixed when the leading one changes.
        flip.setdefault((s,r,x^i,y^j,w),[]).append(hits[idx].all())
    sub=hits[include]
    assert all(len(t)==16 for t in unordered.values())
    assert all(len(t)==8 for t in passed.values())
    assert len(flip)==32
    good=[list(map(int,k)) for k,t in passed.items() if all(t)]
    return dict(n=sub.size,hits=int(sub.sum()),full=len(good),groups=len(passed),success=good,
        both_order=sum(all(t) for t in unordered.values()),order_groups=len(unordered),
        flip=sum(all(t) for t in flip.values()),flip_group_size=len(next(iter(flip.values()))),
        by_question=sub.sum(axis=0).tolist(),by_form=[int(hits[include&(meta[:,6]==w)].sum()) for w in range(2)],
        same=int(hits[include&(meta[:,2]==meta[:,3])].sum()),different=int(hits[include&(meta[:,2]!=meta[:,3])].sum()))
def pick(a,meta,mode,detail=False):
    candidates=np.array(list(product(range(4),repeat=2)))
    r=meta[:,1];p=2*r+meta[:,2];q=2*(1-r)+meta[:,3]
    valid=np.ones((len(meta),len(candidates)),bool);include=np.ones(len(meta),bool)
    if mode=='rank':valid&=candidates[:,0]//2!=candidates[:,1]//2
    elif mode=='opposite':
        valid&=candidates.sum(axis=1)==3;include=meta[:,2]!=meta[:,3]
    elif mode=='given':
        valid&=(candidates[:,0]//2==r[:,None])&(candidates[:,1]//2!=r[:,None])
    else:assert mode=='free'
    assert (valid.sum(axis=1)=={'rank':8,'opposite':4,'given':4,'free':16}[mode]).all()
    scores=a[:,:,0,candidates[:,0]]+a[:,:,1,candidates[:,1]]
    scores=np.where(valid[:,None,:],scores,-np.inf)
    best=scores.argmax(axis=-1)
    delta=-np.diff(np.sort(scores,axis=-1)[...,-2:][...,::-1],axis=-1)[...,0]
    chosen=np.where(delta>EPS,best,-1)
    match=chosen==(4*p+q)[:,None]
    res=summary(match,meta,include)
    res['undecided']=int((chosen[include]<0).sum())
    if detail:res['chosen']=chosen.tolist();res['margin']=delta.tolist()
    return res
def score(a,meta):
    norm=np.abs(a).sum(axis=(2,3),keepdims=True)
    v=np.divide(a,norm,out=np.zeros_like(a),where=norm>1.e-12)
    # Residualize the exact rank by industry contrast. Check via a separate double-centering.
    w=np.array([1,-1,-1,1.])
    b=v-(v@w)[...,None]*w/4
    z=v.reshape(128,2,2,2,2)
    assert np.allclose(b.reshape(z.shape),z.mean(-1,keepdims=True)+z.mean(-2,keepdims=True)-z.mean((-2,-1),keepdims=True))
    modes=['rank','free','opposite','given']
    out={k:{mode:pick(u,meta,mode,mode=='rank') for mode in modes} for k,u in [('full',v),('add',b)]}
    mean=v.reshape(16,4,2,2,2,4).mean(axis=1)
    mean=np.repeat(mean[:,None],4,axis=1).reshape(v.shape)
    o=out['mean']=pick(mean,meta,'rank')
    assert o['hits']%4==0
    o['unique_hits']=o['hits']//4;o['unique_n']=o['n']//4
    for name,vals in [('full',v),('add',b)]:
        reference=np.array([2*meta[:,1]+meta[:,2],2*(1-meta[:,1])+meta[:,3]]).T
        d=np.take_along_axis(vals,reference[:,None,:,None],axis=-1)[...,0]-np.take_along_axis(vals,(reference^1)[:,None,:,None],axis=-1)[...,0]
        assert int((d>EPS).all(axis=2).sum())==out[name]['given']['hits']
        # If leading is written second, it is nearer the attitude slot.
        bypos={}
        for h,rev in enumerate((meta[:,4],meta[:,5])):
            for x in (0,1):
                test=d[rev==x,:,h]
                bypos[f'{h}.{x}']=[int((test>EPS).sum()),int((test< -EPS).sum()),test.size]
        out[name]['bypos']=bypos
    return out
def audit():
    verify('执行封存.json')
    rows,gold,labels,h=data()
    assert np.array_equal(patterns(),labels[::4])
    out={};truth=gold[:,0]
    for k,v in [('grammar',truth),('earliest',gold[:,1]),('latest',gold[:,2]),('never',truth*0)]:
        out[k]=direct(v*2-1,gold,labels,h)
    assert out['grammar']['correct']==4096 and out['never']['correct']==3584
    for k in ('dec','qwen','bloom','smol'):
        a,d,info=load(k,rows)
        out[k]=dict(direct=direct(a,gold,labels,h),metrics={},resources=info)
        print(k,out[k]['direct'])
        for l,x in d.items():
            m=out[k]['metrics'][l]=score(x,labels[::4])
            print(k,l,[ (u,m['full'][u]['hits'],m['full'][u]['full'],m['add'][u]['hits'],m['add'][u]['full']) for u in ['rank','free','opposite','given']],m['mean']['unique_hits'],m['mean']['full'])
    return out
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=audit()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
