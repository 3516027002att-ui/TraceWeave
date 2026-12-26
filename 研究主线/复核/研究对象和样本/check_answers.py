"""Recover every answer and sensitivity directly from the archived prefix observations."""
from check_text import *
sys.path.insert(0,str(ROOT.parent))
from check_choice_arrays import index,validate_scores,check_val
EPS,CLOSE=1e-8,1e-4
def guard(a):
    return {'tie':int(np.sum(abs(a)<=EPS)),'small':int(np.sum((abs(a)>EPS)&(abs(a)<CLOSE)))}
def energy(a):
    # axes b,q,f,m,r,features. Fix both other factors before averaging.
    s,t,n=a.shape[:3]
    assert n==2
    d=np.stack([(np.diff(a,axis=j)**2).sum(axis=-1).reshape(s,t,4) for j in (2,3,4)],axis=2)
    total=d.mean(axis=3)
    keep=[]
    for m in (0,1):
        f=d[:,:,0].reshape(s,t,2,2)[:,:,m,:].mean(axis=-1)
        r=d[:,:,2].reshape(s,t,2,2)[:,:,:,m].mean(axis=-1)
        keep.append(np.stack((f,np.zeros_like(f),r),axis=2))
    return np.stack((total,*keep),axis=2),d
def normalized(a):
    z=a.sum(axis=-1,keepdims=True)
    return np.divide(a,z,out=np.zeros_like(a),where=z>0)
def summarize(e):
    out={}
    for name,h in [('raw',e),('relative',normalized(e))]:
        # A and B must select f and m. C,D ask which source takes effect when M is small.
        w={}
        for j in (0,4):
            u=h[:,j,0];v=h[:,j+1,0]
            d0=u[:,0]-u[:,1:].max(axis=1)
            d1=v[:,1]-v[:,[0,2]].max(axis=1)
            diff=h[:,j+2:j+4,1:,2]-h[:,j+2:j+4,1:,0]
            g=np.stack((d0,d1),axis=1)
            left=diff[:,:,1]
            mod=left-diff[:,:,0]
            valid=(left>EPS)&(mod>EPS)
            hit=(g>EPS).all(axis=1)
            w[str(j//4)]=dict(first=(g>EPS).sum(axis=0).tolist(),ab=int(hit.sum()),
                by_scale=hit.reshape(2,6).sum(axis=-1).tolist(),ab_rows=hit.astype(int).tolist(),
                less_beats=(left>EPS).sum(axis=0).tolist(),more_beats=(diff[:,:,0]>EPS).sum(axis=0).tolist(),
                shift=(mod>EPS).sum(axis=0).tolist(),both_conditions=valid.sum(axis=0).tolist(),
                all=int(np.sum(hit&valid.all(axis=1))),margins=g.tolist(),changes=diff.tolist(),
                small=guard(np.concatenate([g,left,mod],axis=1)))
        w['both_ab']=int(np.sum(np.array(w['0']['ab_rows'])*w['1']['ab_rows']))
        out[name]=w
    return out
def raw_answer(s):
    # s has b,q,f,m,r; p=0/1 means the sign of the two-word gap.
    gold=np.array([[decisions(f,m,r)[q%4] for f,m,r in product(BITS,repeat=3)] for q in range(8)],int).reshape(8,2,2,2)
    expected=np.broadcast_to(gold,s.shape)
    v=np.where(s>EPS,1,np.where(s< -EPS,0,-1))
    ok=v==expected
    syn=(v[:,:4]==v[:,4:])&(v[:,:4]>=0)
    out=dict(right=ok.sum(axis=(0,2,3,4)).tolist(),group=ok.all(axis=(2,3,4)).sum(axis=0).tolist(),
             by_scale=ok.reshape(2,6,8,8).all(axis=3).sum(axis=1).tolist(),
             all_four=ok.reshape(12,2,4,8).all(axis=(2,3)).sum(axis=0).tolist(),
             agrees=syn.sum(axis=(0,2,3,4)).tolist(),s=s.tolist(),small=guard(s),directions={})
    for ax,key in enumerate('fmr',2):
        change=np.diff(expected,axis=ax).reshape(12,8,4)
        pred=np.diff(v,axis=ax).reshape(12,8,4)
        margin=np.diff(s,axis=ax).reshape(12,8,4)
        endpoints=np.logical_and(*np.split(ok,2,axis=ax)).reshape(12,8,4)
        has=np.logical_and(*np.split(v>=0,2,axis=ax)).reshape(12,8,4)
        assert np.array_equal(endpoints&(change!=0),has&(change==pred)&(change!=0))
        def cnt(a):return a.sum(axis=(0,2)).tolist()
        out['directions'][key]=dict(must_change=cnt(change!=0),must_keep=cnt(change==0),
           correct_change=cnt(endpoints&(change!=0)),correct_keep=cnt(endpoints&(change==0)),
           consistent=cnt((pred==0)&(change==0)&has),ranked=cnt((margin*change)>EPS))
    return out
def status(a):
    assert a.shape==(12,2,2,2,3)
    gold=np.array([decisions(f,m,r)[-1] for f,m,r in product(BITS,repeat=3)]).reshape(2,2,2)
    sorted_scores=np.sort(a,axis=-1)
    gap=sorted_scores[...,2]-sorted_scores[...,1]
    pred=np.where(gap>EPS,np.argmax(a,axis=-1),-1)
    mat=np.array([[(pred[:,gold==q]==p).sum() for p in range(3)] for q in range(3)])
    assert mat.sum()+(pred==-1).sum()==96
    return dict(matrix=mat.tolist(),small=guard(gap),full=int((pred==gold).all(axis=(1,2,3)).sum()),scores=a.tolist())
def one(k,claim):
    assert len(claim)==12 and all(len(z)==9 for z in claim)
    errors=[]
    def layout(x):
        a=x.reshape(12,2,2,2,28,-1)
        return a.transpose(0,4,2,3,1,5)
    grid=layout(index(k,'lp'))
    ans=grid[:,1:27:3,...,0]
    other=grid[:,2:27:3,...,0]
    assert ans.shape==other.shape==(12,9,2,2,2)
    s=ans[:,:8]-other[:,:8]
    last=np.stack((ans[:,8],other[:,8],grid[:,27,...,0]),axis=-1)
    out={'binary':raw_answer(s),'triple':status(last)}
    for q in range(9):
        pred=last if q==8 else np.stack((ans[:,q],other[:,q]),axis=-1)
        errors.append(check_val(pred.reshape(12,8,-1),[z[q]['scores'] for z in claim]))
    layers=read(ROOT/'执行'/k/'000.json')['layers']
    for h in map(str,['p',*layers]):
        data=s[...,None] if h=='p' else layout(index(k,h))[:,::3][:,:9]
        e,pairs=energy(data)
        if h=='0':assert (e==0).all()
        for col,v in [('pairs',pairs),('e',e)]:
            errors.append(check_val(v,[[row[col][h] for row in z[:v.shape[1]]] for z in claim]))
        out[h]=summarize(e)
        if h in ('p',str(layers[2])):
            print(k,h,[(z['ab'],z['less_beats'],z['both_conditions'],z['all']) for z in [out[h]['raw']['0'],out[h]['raw']['1']]])
        del data
    print(k,out['binary']['right'],out['binary']['group'],out['triple']['matrix'])
    out['maxerr']=max(errors)
    return out
def audit():
    verify(ROOT/'首次核对封存.json')
    validate_scores()
    results=read(ROOT/'算分/summary.json')
    assert set(results)==set(MODELS)
    return {k:one(k,results[k]) for k in MODELS}
if __name__=='__main__':cli(audit)
