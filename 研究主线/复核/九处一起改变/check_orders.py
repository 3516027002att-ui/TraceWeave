"""Exact verification of the fit bounds and strict comparisons on stored scores, independent of the solver."""
from check_forwards import *
from fractions import Fraction
from itertools import combinations
from collections import defaultdict
def lattice(values,bounded=False):
    f=[Fraction(x).limit_denominator(100000) if bounded else Fraction(x)for x in values]
    scale=math.lcm(*(q.denominator for q in f))
    return np.array([q.numerator*(scale//q.denominator)for q in f],dtype=object),scale
def rows(file):return [json.loads(t) for t in Path(file).read_text(encoding='utf8').splitlines()]
def design(z):
    n=z.shape[0];D=[np.ones(n,dtype=int),*z.T,*(z.T**2)]
    V=[None,np.stack(D,1)]
    for x,y in combinations(z.T,2):D.extend((x*y,x*x*y,x*y*y,x*x*y*y))
    V.append(np.stack(D,1))
    for x,y,t in combinations(z.T,3):D.append(x*y*t)
    V.append(np.stack(D,1))
    return V
def comparison(D,M,v,fam,obj):
    n=len(v)
    pairs={(i,j)for i in range(n)for j in range(n)if v[i]>v[j]+1e-8} if fam=='order'else (
        {(i,-1)for i in range(n)if v[i]>1e-8}|{(-1,i)for i in range(n)if v[i]<-1e-8})
    if obj['feasible'] is True:
        co,scale=lattice(obj['coef'])
        x=list(M@co)+[0]
        assert len(co)==M.shape[1] and all(x[i]>x[j]for i,j in pairs)
        return 0
    assert obj['feasible'] is False
    witness=obj['witness'];assert witness
    weight=np.zeros(n,dtype=np.int64)
    for i,j,t in witness:
        assert (i,j)in pairs and type(t)is int and 0<t<10**7
        if i!=-1:weight[i]+=t
        if j!=-1:weight[j]-=t
    assert (weight@D==0).all()
    return len(witness)
def recheck():
    assert __debug__
    for p in ['顺序检验封存','共同刻度检验封存','两种读数封存','四款合改封存']:checkhash(HERE/(p+'.json'))
    obs=load('两种读数/obs.json');data=obs['scores'];c=np.array(load('成对核对.json')['w'])
    assert list(c)==load('contrast.json')and sum(abs(c))==24
    V=design(np.array(obs['z'],dtype=int))
    assert [np.linalg.matrix_rank(m)for m in V[1:]]==[19,45,54] and not (c@V[3]).any()
    out={};seen={};errors=Counter()
    for r in rows('顺序检验/result.jsonl'):
        degree=r['degree'];key=r['name'];columns=r['cols'];D=V[degree]
        M=D[:,columns]
        if degree not in seen:
            assert len(columns)==np.linalg.matrix_rank(M)==np.linalg.matrix_rank(D)
            seen[degree]=columns
        assert columns==seen[degree]
        v=data[key];true,den=lattice(v);fit=r['fit']
        co,sc=lattice(fit['c']);dual,sd=lattice(fit['dual'],True)
        assert len(dual)==len(true)==55 and np.all(dual@D==0)and sum(abs(dual))<=sd
        hi=Fraction(max(abs((M@co)*den-true*sc)),den*sc)
        lo=Fraction(dual@true,sd*den)
        assert 0<=lo<=hi and abs(float(hi)-fit['err'])<2e-10 and hi-lo<Fraction(1,1000000)
        if degree==3:
            exact=Fraction(abs(c@true),den*24)
            assert lo<=exact<=hi
        errors['fit']=max(errors['fit'],float(hi-lo))
        info={}
        for fam in ('order','preference'):
            count=comparison(D,M,v,fam,r[fam])
            info[fam]=bool(not count)
            info[fam+'_length']=count
        info.update(lower=float(lo),upper=float(hi),span=max(v)-min(v))
        if degree==3:
            plus,minus=[sorted(s for s,t in zip(v,c)if t==u)for u in (1,-1)]
            blocked=any(all(x>y+1e-8 for x,y in zip(a,b))for a,b in [(plus,minus),(minus,plus)])
            assert info['order']==(not blocked)
            info.update(exact=float(exact),frac_of_span=float(exact)/(max(v)-min(v)))
        bucket=out.setdefault(key,{})
        assert str(degree) not in bucket
        bucket[str(degree)]=info
    assert set(out)==set(data) and all(sorted(o)==['1','2','3']for o in out.values())
    allscales=[]
    for r in rows('共同刻度检验/common.jsonl'):
        k,t,w=r['model'],r['kind'],r['w']
        names=[f'{k}:{j}:{q}:{t}'for j in [0,1]if w=='both'or w==str(j)for q in range(9)]
        assert names==r['names'] and r['rule']in ['strict','tol']
        a=[v for name in names for v in data[name]]
        levels=sorted(set(a));assert levels==r['levels']
        assert len(a)-len(levels)==r['true_ties']
        assert sum(n*(n-1)//2 for n in Counter(a).values())==r['tie_pairs']
        gaps=[b-a for a,b in zip(levels,levels[1:])]
        assert min(gaps)>1e-8 and r['near_pairs']==r['near_cell_pairs']==0
        assert r['feasible'] is True
        y=[int(u)for u in r['coef']]
        assert all(Fraction(u)==yy for u,yy in zip(r['coef'],y))
        assert len(y)==len(levels)and all(b>a for a,b in zip(y,y[1:]))
        mapping=dict(zip(levels,y))
        for name in names:assert sum(int(cc)*mapping[s]for cc,s in zip(c,data[name]))==0
        allscales.append(dict(k=k,t=t,w=w,rule=r['rule'],levels=len(y),ties=r['true_ties'],min_diff=min(gaps),range=y[-1]-y[0]))
    assert len({tuple(q[i] for i in ('k','t','w','rule'))for q in allscales})==len(allscales)==48
    print('verified',len(out)*3,len(allscales),'gap',errors)
    for degree in ('1','2','3'):
        print(degree,[(tag,sum(r[degree][tag]for r in out.values()))for tag in ('preference','order')],min(r[degree]['lower']for r in out.values()),max(r[degree]['upper']for r in out.values()))
    for k in ['qwen','dec','bloom','smol']:
        for kind in ['raw','linear']:
            sub=[r for name,r in out.items()if name.startswith(k+':')and name.endswith(kind)]
            print(k,kind,*[sum(r[d][tag]for r in sub)for d,tag in [('1','preference'),('2','order')]],min(r['3']['exact']for r in sub),max(r['3']['exact']for r in sub))
    save('顺序与刻度核对.json',dict(single=out,scales=allscales,errors=errors))
if __name__=='__main__':recheck()
