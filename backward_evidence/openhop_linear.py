"""Low-cost linear and document-pair comparisons, fitted only on design labels."""
from openhop_fit import *
from openhop_light import index,features
from itertools import combinations

def pair_features(ix,q,X):
    forms,terms,loc,units,docs,by,inc,out,assoc=ix
    from openhop_light import compact,STOP
    ws=compact(q)
    seen=set(ws)-STOP
    hits=[seen&a for a in docs]
    v=[]
    for i,ls in enumerate(by):
        row=X[ls[0],:13].tolist()+[float(X[ls,16].max())] if ls else [0.]*14
        v.append(np.asarray(row))
    candidates=list(combinations(range(len(by)),2))
    rows=[]
    for i,j in candidates:
        a,b=v[i],v[j]
        links=[int(j in out[i]),int(i in out[j])]
        y=[len(hits[i]|hits[j]),len((terms[i]|terms[j])&seen),len(hits[i]&hits[j]),
           min(len(hits[i]-hits[j]),len(hits[j]-hits[i])),sum(links),
           sum(j in assoc[k] for k in by[i])+sum(i in assoc[k] for k in by[j]),
           max(a[6]*links[0],b[6]*links[1]),min(a[6]*links[0],b[6]*links[1]),
           len(inc[i]|inc[j]),len(out[i]|out[j])]
        rows.append(np.concatenate((a+b,np.minimum(a,b),y)))
    return candidates,np.asarray(rows,dtype=np.float64)
def train():
    import sklearn
    from sklearn.linear_model import LogisticRegression
    xs={m:[] for m in ('lin21','lin29','docpair')};y=[];z=[]
    for d in examples('design'):
        c,q=d['context'],d['question']
        ix=index(c)
        loc=ix[2]
        hit,ok=target(d,loc)
        assert ok
        gold={loc[j][0] for j in hit}
        for k in range(len(loc)):y.append(int(k in hit))
        for name in ['lin21','lin29']:
            x=features(ix,q,name=='lin29')
            xs[name].append(x)
        pairs,B=pair_features(ix,q,xs['lin21'][-1])
        z.extend([int(set(p)==gold) for p in pairs])
        xs['docpair'].append(B)
    result={}
    for name in xs:
        X=np.asarray(np.vstack(xs[name]),dtype=np.float64)
        mean=X.mean(0);dev=X.std(0);dev[dev==0]=1
        m=LogisticRegression(C=1,max_iter=500,tol=1e-7,solver='lbfgs').fit((X-mean)/dev,z if name=='docpair' else y)
        assert m.n_iter_[0]<500
        w=m.coef_[0]/dev
        result[name]=dict(w=w.tolist(),b=float(m.intercept_[0]-mean@w),n=int(X.shape[0]),steps=int(m.n_iter_[0]))
    save('openhop_linear.json',dict(fitted=result,script=sha(Path(__file__).read_bytes()),version=sklearn.__version__,source=DIGEST))
    print('fitted',len(y),sum(y),len(z),sum(z))
def load():
    spec=json.loads((BASE/'openhop_linear.json').read_bytes())
    assert spec['script']==sha(Path(__file__).read_bytes()) and spec['source']==DIGEST
    return {m:(np.asarray(z['w']),z['b']) for m,z in spec['fitted'].items()}
def apply(model,x):
    w,b=model
    return x@w+b
def pred(q,c,models):
    ix=index(c)
    x=features(ix,q,False)
    y=features(ix,q,True)
    pairs,p=pair_features(ix,q,x)
    pair=pairs[int(np.argmax(apply(models['docpair'],p)))] if pairs else tuple(range(len(c['title'])))
    return dict(lin21=apply(models['lin21'],x).tolist(),lin29=apply(models['lin29'],y).tolist()),pair
if __name__=='__main__':train()
