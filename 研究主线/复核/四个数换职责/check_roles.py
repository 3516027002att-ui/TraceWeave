"""Independently parse the roles from prompts. Never infer role identity from the score."""
from pack import *
sys.path.insert(0,str(ROOT.parent))
from check_choice_arrays import check_val, validate_scores
V=list(permutations(range(4)))
X=list(combinations(range(4),2))
EPS=1e-8
def other(pi,x):
    v=V[pi];a,b=X[x]
    return V.index(tuple(v[b] if i==a else v[a] if i==b else t for i,t in enumerate(v)))
Z=np.array([[other(i,x) for i in range(24)] for x in range(6)])
def parse(text):
    L,H=[int(x) for x in re.findall(r'(\d+) records (?:from 0\.08|at or above 0\.15)',text)]
    M,N=[int(x) for x in re.findall(r'takes (\d+) records',text)]
    r=int('rule is to take any available' in text)
    v=[L,H,M,N]
    b=bags.index(sorted(v));levels=tuple(bags[b].index(i) for i in v)
    u=V.index(levels)
    c=4*(L>H)+2*(M<N)+r
    p=X.index(tuple(sorted(levels[:2])))
    # Count all possible high-group sizes, or the lowest-reading allocation.
    feasible=[k for k in range(H+1) if 0<=M-k<=L]
    if not r:feasible=feasible[:1]
    assert feasible
    a={k>0 for k in feasible}
    return b,r,u,p,c,[False not in a,True in a,len(a)>1]

def reconstruct(k,docs,paths):
    dim=960 if k=='smol' else 1024
    S=np.full((2,12,3,2,24),np.nan)
    H=np.full((*S.shape,dim),np.nan)
    Y=np.full((3,2,24),-1)
    ids=np.full((6,8),-1)
    for info in paths.values():
        k0=info['old'];name=info['g'];rows=docs[k0][name]
        root=(prior if k0 else ROOT)/'执行'/k
        a=read(root/(name+'.json'))
        with np.load(root/(name+'.npz'),allow_pickle=False) as z:h=z['16' if k=='smol' else '12']
        assert len(a['refs'])==len(rows)==72
        idx=orders.index(info['order'])
        for pos in range(0,72,3):
            text=rows[pos][4]
            d,r,pi,p,i,truth=parse(text)
            assert [d,r,p]==[info['bag'],info['r'],info['p']]
            assert ids[p,i] in (-1,pi)
            ids[p,i]=pi
            group,t=divmod(pos//3%6,3)
            g=idx+6*group
            assert Y[t,r,pi] in (-1,truth[t])
            Y[t,r,pi]=truth[t]
            terms=[slice(*a['refs'][pos+j][-2:]) for j in range(3)]
            assert terms[0].stop-terms[0].start==1
            y,n=[sum(a['lp'][s]) for s in terms[1:]]
            assert np.isnan(S[d,g,t,r,pi])
            S[d,g,t,r,pi]=y-n
            H[d,g,t,r,pi]=h[terms[0].start]
    assert np.isfinite(S).all() and np.isfinite(H).all() and Y.min()==0 and ids.min()==0
    return S,H,Y,ids

def exchanges(S,H,Y,raw):
    D=np.array(raw['D'])
    assert D.shape==(*S.shape,6)
    edge=np.empty((2,12,3,6,5))
    for x,z in enumerate(Z):
        check_val(np.linalg.norm(H-H[...,z,:],axis=-1),D[...,x])
        idx=z>np.arange(24)
        ds=(S-S[...,z])[...,idx]
        dg=(Y-Y[...,z])[...,idx]
        gap=ds*dg
        edge[...,x,0]=(dg!=0).sum((-1,-2))
        edge[...,x,1]=(gap>0).sum((-1,-2))
        edge[...,x,2]=((dg!=0)&(ds==0)).sum((-1,-2))
        edge[...,x,3]=abs(ds).mean((-1,-2))
        edge[...,x,4]=D[...,idx,x].mean((-1,-2))
    check_val(edge,raw['edge'])
    return D,edge

def margins(A,B):
    z=np.asarray(A)-np.asarray(B)
    return dict(n=int(z.size),strict=int((z>0).sum()),clear=int((z>EPS).sum()),
                tie=int((abs(z)<=EPS).sum()),min=float(z.min()),max=float(z.max()))

def compare_cross(S,D):
    # Same 2 numbers exchanged in either the active roles (L,M) or the other pair (H,N).
    # Match the two other roles in both orders separately.
    out={}
    LM,HN=X.index((0,2)),X.index((1,3))
    und=[i for i,v in enumerate(V) if v[0]<v[2]]
    for tag,order in [('parallel',[1,0,3,2]),('crossed',[3,0,1,2])]:
        ctl=[V.index(tuple(V[i][a] for a in order)) for i in und]
        assert len(set(ctl))==12
        for u,v in zip(und,ctl):
            assert (V[u][0],V[u][2])==(V[v][1],V[v][3])
        a,b=magnitudes(S,LM,und),magnitudes(S,HN,ctl)
        out[tag]=dict(score=margins(a,b),middle=margins(D[...,und,LM],D[...,ctl,HN]))
    return out

def magnitudes(S,x,idx):
    return abs(S[...,idx]-S[...,Z[x,idx]])

def ranks(S,ref):
    # Use all 24 permutations; reverse direction of each comparison as needed.
    signed=S-S[...,Z[1]]
    toll=[]
    rows=[]
    for a,b in X:
        use=[i for i,v in enumerate(V) if (v[0],v[2])==(a,b)]
        gaps=signed[...,use]
        rows.append(dict(pair=[a,b],right=int((gaps>0).sum()),wrong=int((gaps<0).sum()),
                         tie=int((gaps==0).sum()),near=int((abs(gaps)<=EPS).sum()),
                         least=float(gaps.min()),at=np.unravel_index(gaps.argmin(),gaps.shape)))
        rows[-1]['at']=[int(i) for i in rows[-1]['at']]
    for z in V:
        expected=[i for i,v in enumerate(V) if z[v[2]]>z[v[0]]]
        assert len(expected)==12
        toll.append(int((signed[...,expected]<=0).sum()))
    assert toll==ref and toll[0]==sum(48-x['right'] for x in rows)
    return dict(witness=rows,all_rank_costs=toll,minimum=min(toll),
                argmin=[list(V[i]) for i,c in enumerate(toll) if c==min(toll)])

def local(S,H,Y,ids,ref):
    # Scores [12,2,24], truth [2,24]. Rows in each cube only differ by c, m, r.
    out=[]
    r=np.arange(8)%2
    B=(np.arange(256)[:,None]>>np.arange(8))&1
    for p,u in enumerate(ids):
        s=S[:,r,u];h=H[:,r,u];y=Y[r,u]
        symbol=int(y@(1<<np.arange(8)))
        assert np.array_equal(B[symbol],y)
        costs=np.zeros(256,int)
        axes={}
        for axis,label in [(4,'capacity'),(2,'main'),(1,'rule')]:
            a=np.where((np.arange(8)&axis)==0)[0];b=a^axis
            ds=s[:,a]-s[:,b]
            dy=y[a]-y[b]
            pred=B[:,a]-B[:,b]
            costs+=((ds[None,:,:]*pred[:,None,:]<=0)&(pred[:,None,:]!=0)).sum((1,2))
            dh=np.linalg.norm(h[:,a]-h[:,b],axis=2)
            z=dy!=0;gap=ds*dy
            item=dict(changed=12*int(z.sum()),right=int((gap>0).sum()),
                clear=int((gap>EPS).sum()),ties=int((ds[:,z]==0).sum()),
                max_s=abs(ds).max(1).tolist(),max_h=dh.max(1).tolist())
            if z.any() and not z.all():
                for key,w in [('s',abs(ds)),('h',dh)]:
                    item[key]=margins(w[:,z].min(1),w[:,~z].max(1))
            axes[label]=item
        assert costs.tolist()==ref[p]
        assert costs[symbol]==sum(o['changed']-o['right'] for o in axes.values())
        z=np.where(costs[1:-1]==0)[0]+1
        arg=np.where(costs[1:-1]==min(costs[1:-1]))[0]+1
        ok=(s*(2*y-1)>EPS)
        leaders={}
        for key in ('max_s','max_h'):
            values=np.array([x[key] for x in axes.values()])
            leaders[key]=np.where((values>=values.max(0)-EPS).sum(0)>1,-1,values.argmax(0)).tolist()
        out.append(dict(truth=symbol,errors=int(costs[symbol]),min_informative=int(costs[arg[0]]),
                        argmin=arg.tolist(),zero=z.tolist(),unique=bool(z.tolist()==[symbol]),
                        differences=[int(i^symbol).bit_count() for i in arg],
                        correct=int(ok.sum()),all8=int(ok.all(1).sum()),axes=axes,leaders=leaders))
    return out

def inspect_roles():
    validate_scores()
    verify(prior/'执行封存.json');verify(prior/'算分封存.json')
    data,_=validate()
    docs={False:data,True:read(prior/'cases.json')}
    paths=mapping()
    assert paths==read(ROOT/'批次来源.json')
    raw=read(ROOT/'算分/result.json')
    assert set(raw)==set(MODELS)
    result={}
    for k in MODELS:
        S,H,Y,ids=reconstruct(k,docs,paths)
        check_val(S,raw[k]['S'])
        D,edge=exchanges(S,H,Y,raw[k])
        out=[]
        for d in range(2):
            cuts=np.array(raw[k]['cuts'][d])
            loc=[local(S[d,:,t],H[d,:,t],Y[t],ids,cuts[:,t].tolist()) for t in range(3)]
            assert [e['truth'] for e in loc[0]]==[255,63,15,51,3,0]
            r=ranks(S[d,:,0],raw[k]['rank_cost'][d])
            v=compare_cross(S[d,:,0],D[d,:,0])
            counts=edge[d,:,:,:,:3].sum(axis=0).astype(int)
            assert 288-counts[0,1,1]==r['all_rank_costs'][0]
            assert counts[0,4,0]==0
            out.append(dict(cubes=loc,ranking=r,versus=v,edges=counts.tolist(),
                       changed_clear_groups=(edge[d,:,:,:,0]==edge[d,:,:,:,1]).sum(0).tolist()))
            print(k,d,'L,M',counts[0,1].tolist(),'min',r['minimum'],r['argmin'][:4],
                'cubes',[(x['truth'],x['errors'],x['zero'][:4],x['all8']) for x in loc[0]],
                'matched',[(m,n['score']['clear'],n['middle']['clear']) for m,n in v.items()])
        result[k]=out
        del S,H,Y,D
    return result

if __name__=='__main__':cli(inspect_roles)
