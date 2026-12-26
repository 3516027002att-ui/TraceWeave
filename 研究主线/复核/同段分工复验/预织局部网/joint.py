"""Diagnostics on eight existing versions only. No forward or weight access."""
from separate import B,K,D,get,put,sha,np,sys,psutil,time,sign,prepare,index,separator,U,V,Y,E
from itertools import product
Q=np.array(list(product([1.,-1.], repeat=3)))
x,y,z=Q.T
W=np.stack([x**0,x,y,z,x*y,x*z,y*z,x*y*z],axis=1)
F=['one','x','y','z','xy','xz','yz','xyz']
assert np.array_equal(W.T@W,8*np.eye(8))
def files():
    return {f:sha(B/f) for f in ['joint.md','joint.py','separate.py','separate.json','separate.fix.json','probe.py','transfer.py']}
def old_model(h,rec):
    coeff=W.T@h/8
    err=float(abs(h-W@coeff).max())
    assert err<1e-11
    out={}
    for q,kind in enumerate(['L','P']):
        pointer=2+q
        other=5-pointer
        for field,t,tag in [('x',1,U),('pointer',pointer,V),('direct',4+q,Y)]:
            i,=np.where((W.T==W[:,t]*W[:,other]).all(1))[0]
            base,mod=coeff[t],coeff[i]
            u,v=base+mod,base-mod
            a,b=float(base@base),float(mod@mod)
            assert abs((u@v)-(a-b))<1e-10
            d={}
            for s in [1.,-1.]:
                src=W[:,other]==s
                assert np.array_equal(W[src,t],tag)and np.array_equal(W[~src,t],tag)
                fn,m=separator(h[src],tag)
                trained=np.array(fn(h[src]));scores=np.array(fn(h[~src]))
                keys=[format(n,'03b') for n in np.where(~src)[0]]
                assert all(abs(float(v)-rec[key][kind][field]['score'])<1e-10 for key,v in zip(keys,scores,strict=True))
                avg=lambda vec:float((fn(vec)-np.array(fn(np.zeros_like(vec))))[0]) if vec.ndim==2 else float(fn(vec)-fn(0*vec))
                source=float(tag@trained/4);test=float(tag@scores/4)
                assert abs(source-avg(base+s*mod))<1e-10 and abs(test-avg(base-s*mod))<1e-10
                half=(trained+scores)/2
                d[str(int(s))]=dict(source=source,target=test,base=avg(base),mod=s*avg(mod),
                    correct=int((scores*tag>E).sum()),mean_correct=int((half*tag>E).sum()),
                    gap=float(min(scores[tag>0])-max(scores[tag<0])))
            out[kind+'.'+field]=dict(term=F[t],change=F[i],base_sq=a,change_sq=b,
                    dot=float(u@v),cos=float((u@v)/np.linalg.norm(u)/np.linalg.norm(v)) if np.any(u)and np.any(v)else None,folds=d)
    return dict(norm_sq={n:float(v@v)for n,v in zip(F,coeff,strict=True)},residual=err,contrasts=out)
def axes(features,h,method):
    # Receives only the seven training rows. No label-dependent operation on any test vector.
    assert features.shape==(7,7) and h.shape[0]==7
    if method=='interp':
        c=np.linalg.solve(features,h)
        assert np.max(np.abs(features@c-h))<1e-10
    rows={}
    for t in [1,2,3,4,5]:
        if method=='interp':
            center=c[0]
            others=np.delete(c[1:],t-1,axis=0).T
            w=c[t]-others@np.linalg.lstsq(others,c[t],rcond=1e-11)[0]
            scale=max(np.linalg.norm(v-center) for v in h)
            if np.linalg.norm(w)>1e-11:
                assert np.max(np.abs(others.T@(w/np.linalg.norm(w))))<1e-9
        else:
            bit=t if t<=3 else 1
            pairs=[(i,j)for i,j in product(range(7), repeat=2)if features[i,t]==1 and features[j,t]==-1
                   and (features[i,1:4]!=features[j,1:4]).sum()==1 and features[i,bit]!=features[j,bit]]
            assert len(pairs)==3
            a,b=map(list,zip(*pairs))
            center=(h[a]+h[b]).mean(0)/2
            w=(h[a]-h[b]).mean(0)/2
            scale=max(np.linalg.norm(v-center)for v in h[a+b])
        magnitude=np.linalg.norm(w)
        direction=np.zeros_like(w)if magnitude<1e-11 or scale<1e-11 else w/magnitude/scale
        train=(h-center)@direction*features[:,t]
        if method=='interp':assert max(train)-min(train)<1e-9
        rows[t]=(center,direction,float(min(train)))
    return rows,c if method=='interp'else None
def predict(axes,vector):
    return {F[t]:float((vector-c)@w) if m>E else 0. for t,(c,w,m)in axes.items()}
def holdout(h,method):
    coeff=W.T@h/8
    traces={}
    errors=[]
    for t in range(8):
        train=np.arange(8)!=t
        ax,fitted=axes(W[train,:7],h[train],method)
        # For a direction that fails to separate its training data, abstain.
        scores=predict(ax,h[t])
        nv={q:sign(v)for q,v in scores.items()}
        truth=W[t]
        paper=[nv['x']*nv[role]for role in ['y','z']]
        direct=[nv[role]for role in ['xy','xz']]
        hit={key:nv[key]==int(truth[F.index(key)]) for key in nv}
        trace=dict(scores=scores,hit=hit,fields=all(hit[q]for q in 'xyz'),
            product=paper==truth[4:6].tolist(),direct=direct==truth[4:6].tolist(),
            agrees=paper[0]*paper[1]==int(truth[6]))
        assert not trace['fields'] or trace['product']
        if method=='interp':
            residual=h[t]-truth[:7]@fitted
            expected=8*truth[7]*coeff[7]
            errors.append(float(max(abs(residual-expected))))
            terms={}
            for j,(_,w,m)in ax.items():
                r=float(truth[j]*(expected@w))
                if m>E:assert abs(scores[F[j]]*truth[j]-m-r)<1e-9
                terms[F[j]]=dict(train=m,extra=r)
            trace['margin_terms']=terms
        traces[format(t,'03b')]=trace
    assert not errors or max(errors)<1e-10
    stats={key:sum(v[key] for v in traces.values())for key in ('fields','product','direct','agrees')}
    stats.update({key:sum(v['hit'][key]for v in traces.values())for key in F[1:6]})
    return dict(stats=stats,err=max(errors,default=0.),rows=traces)
def controls():
    # h contains all nonconstant effects through second order along independent axes.
    identity=W[:,1:7]
    perfect=holdout(identity,'interp')['stats']
    assert perfect['fields']==perfect['product']==perfect['direct']==8
    a=identity.copy()
    a[:,1]=a[:,1]+W[:,7]*3
    holds=holdout(a,'interp')['stats']
    wrong=holdout(np.eye(8),'interp')['stats']
    assert not any(wrong[n] for n in ['x','y','z','fields']) and wrong['product']==8
    for name in ('interp','pairs'):
        assert all(v==0 for v in holdout(identity*0,name)['stats'].values())
    leak=sum(np.array_equal(-W[np.arange(8)!=i,1:].sum(0),W[i,1:]) for i in range(8))
    assert leak==8
    return dict(orthogonal=perfect,with_three_way=holds,onehot=wrong,missing_only=leak,
                constant_former=sum(int(a==b==1)for a,b in Q[:,1:]),
                bag_agreement=sum(int((a+b!=0)==(a==b)) for a,b in Q[:,1:]))
def run():
    base=get('separate.json')
    assert sha(B/'separate.json')=='7a10a68c124fa05b84f7fbd4799e3c4f8355cedce81287c3e7488cfa39252223'
    obs=index()
    result={}
    for k in K:
        if psutil.virtual_memory().available/2**20<335:raise SystemExit('memory')
        addr=prepare(k,obs)
        assert addr['endpoints']==base['results'][k]['B']['endpoints']
        idx=[addr['endpoints'][code][-1]for code in sorted(obs)]
        assert [obs[code]['factors']for code in sorted(obs)]==Q.tolist()
        with np.load(D/(k+'.states.npz'),allow_pickle=False)as f:
            x=f['h0'][idx].astype('f8')
            assert np.max(np.abs(x-x[0]))==0
            for method in ['interp','pairs']:assert not any(holdout(x,method)['stats'].values())
            h=f['h12'][idx].astype('f8')
        result[k]=dict(old=old_model(h,base['results'][k]['B']['layers']['12']['last']['rows']),
            **{m:holdout(h,m) for m in ['pairs','interp']})
        # Hold the fit for each test row fixed. Try substituting every other row's state.
        for method in ('interp','pairs'):
            null={}
            for field in ('product','fields','direct'):
                v=0
                for t in range(8):
                    row=result[k][method]['rows'][format(t,'03b')]
                    mask=np.arange(8)!=t
                    a,_=axes(W[mask,:7],h[mask],method)
                    for j in range(8):
                        pred=predict(a,h[j])
                        vals={name:sign(q)for name,q in pred.items()}
                        direct=[vals['xy'],vals['xz']]==W[t,4:6].tolist()
                        check=dict(fields=[vals[q]for q in 'xyz']==W[t,1:4].tolist(),direct=direct,
                            product=[vals['x']*vals[p]for p in 'yz']==W[t,4:6].tolist())
                        if j==t:assert row[field]==check[field]
                        else:v+=int(check[field])
                null[field]=v
            result[k][method]['wrong_state_out_of_56']=null
    return dict(plan=sha(B/'joint.plan.json'),controls=controls(),models=result)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['seal'],['write'],['check'],['self'])
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if sys.argv[1]=='self':print(controls());sys.exit()
    if sys.argv[1]=='seal':
        assert not (B/'joint.json').exists()
        put('joint.plan.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),pins=files()))
        print(sha(B/'joint.plan.json'));sys.exit()
    assert files()==get('joint.plan.json')['pins']
    obj=run()
    if sys.argv[1]=='write':put('joint.json',obj)
    assert obj==get('joint.json')
    for k,o in obj['models'].items():
        print(k,{n:round(v,6)for n,v in o['old']['norm_sq'].items()})
        for n in ['L.pointer','P.pointer']:
            d=o['old']['contrasts'][n]
            print(k,n,round(d['cos'],4),[(round(v['source'],4),round(v['target'],4),v['correct'],v['mean_correct'])for v in d['folds'].values()])
        for m in ['pairs','interp']:print(k,m,o[m]['stats'],o[m]['wrong_state_out_of_56'])
    print(sha(B/'joint.json'),psutil.Process().memory_info().peak_wset/2**20)
