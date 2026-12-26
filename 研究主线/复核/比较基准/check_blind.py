"""Check the blind four-way code using explicit Cartesian splits and full vectors."""
from check_frame import read,verify,HERE,load,data,EPS,argparse,Path,json,np
from pack_blind import count,word,trig
from itertools import product,combinations

def candidates(labels):
    size=16//(1<<len(labels))
    if not labels:groups=[list(range(16))]
    else:
        buckets={}
        for i,code in enumerate(zip(*labels)):buckets.setdefault(code,[]).append(i)
        groups=list(buckets.values())
    assert all(len(g)==size for g in groups)
    opts=[list(combinations(g,size//2)) for g in groups]
    opts[0]=[v for v in opts[0] if 0 in v]
    lists=sorted(tuple(sorted(sum(choice,()))) for choice in product(*opts))
    V=-np.ones((len(lists),16),dtype=np.int16)
    V[np.arange(len(lists))[:,None],np.array(lists)]=1
    return V
def energy(K,V):return ((V@K)*V).sum(axis=1)
def settle(h,g,perm,expected,rows,origin):
    c=h-h[:16].mean(axis=0);t=c[:16][perm];K=t@t.T
    np.testing.assert_allclose(K,g,rtol=1e-10,atol=1e-9)
    b=origin[perm];labels=[];record=[]
    for step,obj in enumerate(expected):
        V=candidates(labels);v=energy(K,V)
        inds=np.flatnonzero(v.max()-v<=1e-10*max(1,abs(v.max())))
        assert len(V)==obj['n']==[6435,2450,648,128][step]
        assert np.isclose(obj['best'],v.max(),rtol=1e-9,atol=1.e-9)
        assert np.isclose(obj['second'],np.sort(v)[-2],rtol=1e-9,atol=1.e-9)
        assert len(inds)==obj['ties']
        assert obj['first_ties']==[np.flatnonzero(V[i]>0).tolist() for i in inds[:16]]
        assert V[inds[0]].tolist()==obj['pick']
        pick=V[inds[0]]
        def tags(u):
            match=np.flatnonzero(abs(u@b)==16)
            return 'drsm'[match[0]] if len(match) else '?'
        tag=tags(pick)
        possible=sorted(set(tags(V[i]) for i in inds)) if len(inds)<=8 else ['?'] # at most four intended columns
        assert len(inds)<=4 or '?' in possible
        if len(inds)>8:possible=sorted(set('drsm'[i] for i in np.where(abs(V[inds]@b)==16)[1])|{'?'})
        record.append(dict(chosen=tag,tie_options=possible,ties=len(inds),gap=float(v.max()-np.sort(v)[-2]),
              correlations=(pick@b/16).tolist()))
        labels.append(tuple(pick))
    assert len(record)==4
    Z=np.asarray(labels).T[np.argsort(perm)]
    assert len(set(map(tuple,Z)))==16 and np.array_equal(Z.T@Z,16*np.eye(4))
    target=np.tile(Z,(8,1))
    centers=np.array([h[:16][k>0].mean(axis=0)-h[:16][k<0].mean(axis=0) for k in Z.T])
    norms=(centers**2).sum(axis=1)
    pred=np.divide(c@centers.T,norms,out=np.zeros((128,4)),where=norms>1e-12)
    ok=(pred*target>EPS).all(axis=1)
    ratio=16*np.trace(K)
    weights=[float(energy(K,u.T).sum()/ratio) if ratio>1e-12 else None for u in (b,np.array(labels).T)]
    return dict(picks=record,code=Z.tolist(),match=''.join(o['chosen'] for o in record),
                fraction=weights,train=int(ok[:16].sum()),test=int(ok[32:].sum()),
                by_style=ok[32:].reshape(3,32).sum(axis=1).tolist(),
                stable=np.flatnonzero(ok[32:].reshape(6,16).all(axis=0)).tolist(),passes=np.flatnonzero(ok[32:]).tolist())
def main():
    verify('无标签前.json');verify('无标签封存.json');verify('执行封存.json')
    rows,x,y=data();b=x[:16,[4,2,3,5]]
    chosen=read(HERE/'无标签/chosen.json');packed=read(HERE/'packed.json')
    assert packed==read(HERE/'无标签/packed.json')
    keys=read(HERE/'key.json');index={name:(j,p) for j,(name,p) in keys.items()}
    assert set(chosen)==set(packed)==set(keys) and len(index)==58
    res={}
    def add(name,h):
        j,p=index[name]
        a=res[name]=settle(h,packed[j],p,chosen[j],rows,b)
        if ('/' not in name or name.split('.')[-1] in ['12','16'] or '/score' in name):
            print(name,a['match'],[o['ties'] for o in a['picks']],a['train'],a['test'],len(a['stable']),[round(u,3) if u!=None else None for u in a['fraction']])
    add('word',count(rows,word));add('trig',count(rows,trig))
    for k in ['dec','qwen','bloom','smol']:
        a,v,_=load(k,rows)
        add(k+'/score8',a.reshape(128,-1));add(k+'/score4',a[:,:,0]-a[:,:,1])
        for l,t in v.items():
            add(k+'/body.'+l,t[:,0])
            add(k+'/all.'+l,t[:,1:].reshape(128,-1))
            add(k+'/delta.'+l,(t[:,1::2]-t[:,2::2]).reshape(128,-1))
    assert set(res)==set(index)
    return res
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
