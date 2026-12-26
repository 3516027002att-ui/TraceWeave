"""A test on paired states with opposite labels. Reuses eight cached final token vectors."""
from joint import B,K,D,Q,W,index,prepare,get,put,sha,sign,E,np,sys,time,psutil,product
from itertools import combinations
def pin():
    return {n:sha(B/n) for n in ('twins.md','twins.py','joint.py','joint.json','separate.py','probe.py','transfer.py','../指代四模型/roles.json')}
def cos(w,p,q):
    d=p-q
    z=np.linalg.norm(w)*np.linalg.norm(d)
    return float(w@d/z) if z else 0.
def score(h):
    high=W[:,7]@h/8
    bound=float(4*np.linalg.norm(high))
    counts={};details={}
    for method in ['plane','mean']:
        rows={};pred=np.zeros((8,3),dtype=int)
        for t in range(3):
            d={}
            for i in range(8):
                if Q[i,t]<0:continue
                j=i^(4>>t)
                key=tuple(int(z) for z in np.delete(Q[i],t))
                assert Q[j,t]==-1 and np.array_equal(np.delete(Q[j],t),key)
                d[key]=[i,j]
            for (p,q),(i,j) in d.items():
                train=[(a,b,(h[u]-h[v])/2)for (a,b),(u,v)in d.items()if u!=i]
                assert len(train)==3 and len({j0 for a,b,z in train for j0 in d[a,b]})==6
                ph,qh=-sum(a for a,b,z in train),-sum(b for a,b,z in train)
                assert (ph,qh)==(p,q)
                mean=sum(z for a,b,z in train)/3
                plane=sum(z if a==ph or b==qh else -z for a,b,z in train)
                w=mean if method=='mean'else plane
                s=cos(w,h[i],h[j])
                assert abs(s+cos(w,h[j],h[i]))<1e-12
                pred[i,t]=sign(s);pred[j,t]=-sign(s)
                real=(h[i]-h[j])/2
                assert np.max(np.abs(real-plane-4*p*q*high))<1e-11
                mag=float(np.linalg.norm(real))
                guarantee=(mag-bound)/(mag+bound) if mag>bound else -1.
                if method=='plane' and guarantee>=0:assert s>=guarantee-1e-10
                rows['xyz'[t]+format(i,'03b')]=dict(positive=i,negative=j,cos=s,
                    correct=sign(s)==1,tie=sign(s)==0,norm=mag,guarantee=guarantee if method=='plane'else None)
        scores={l:sum(r['correct']for k,r in rows.items()if k.startswith(l)) for l in 'xyz'}
        scores['both']=int(((pred[:,0]*pred[:,1]==W[:,4])&(pred[:,0]*pred[:,2]==W[:,5])).sum())
        scores['fields']=int(np.all(pred==Q,axis=1).sum())
        scores['tie']=sum(r['tie']for r in rows.values())
        if method=='plane':scores['sufficient']=sum(r['guarantee']>E for r in rows.values())
        assert all(2*scores[l]==(pred[:,i]==Q[:,i]).sum()for i,l in enumerate('xyz'))
        counts[method]=scores;details[method]=dict(rows=rows,decisions=pred.tolist())
    return dict(counts=counts,details=details,bound=bound)
def controls():
    out={}
    for name,h in [('zero',Q*0),('id',np.eye(8)),('fields',Q),('agree',W[:,6:7]),('xyz',W[:,7:8])]:
        a=score(h)['counts']
        if name in ('zero','id'):assert all(r['tie']==12 for r in a.values())
        if name=='fields':assert all(r['fields']==8 for r in a.values())
        if name=='agree':
            assert a['plane']['x']==0 and a['plane']['y']==a['plane']['z']==4
            assert a['mean']['y']==a['mean']['z']==0
        if name=='xyz':assert all(r['fields']==0 for r in a.values())
        out[name]=a
    return out
def run():
    records={}
    obs=index()
    check=get('../指代四模型/roles.json')
    for k in K:
        if psutil.virtual_memory().available/2**20<330:raise SystemExit('memory')
        e=prepare(k,obs)
        indices=[e['endpoints'][code][-1]for code in sorted(obs)]
        ids=get(D/(k+'.input.json'))['ids']
        for t,field in enumerate(['order','lit_slot','paper_slot']):
            expected=check['models'][k]['coordinates'][field]
            assert len(expected)==[14,1,1][t]
            for i,j in combinations(range(8),2):
                if (i^j)!=(4>>t):continue
                a,b=[ids[obs[format(key,'03b')]['i']] for key in [i,j]]
                assert [p for p,(u,v)in enumerate(zip(a,b,strict=True))if u!=v]==expected
        with np.load(D/(k+'.states.npz'),allow_pickle=False)as f:
            assert score(f['h0'][indices].astype('f8'))['counts']['plane']['tie']==12
            records[k]=score(f['h12'][indices].astype('f8'))
            assert abs(records[k]['bound']**2/16-get('joint.json')['models'][k]['old']['norm_sq']['xyz'])<1e-10
    return dict(plan=sha(B/'twins.plan.json'),literal_exact=len(obs),controls=controls(),models=records)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['seal'],['write'],['check'])
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if sys.argv[1]=='seal':
        print(controls())
        assert not (B/'twins.json').exists()
        put('twins.plan.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),pins=pin()))
        print(sha(B/'twins.plan.json'));sys.exit()
    assert get('twins.plan.json')['pins']==pin()
    r=run()
    if sys.argv[1]=='write':put('twins.json',r)
    assert r==get('twins.json')
    for k,v in r['models'].items():print(k,v['counts'])
    print(sha(B/'twins.json'))
