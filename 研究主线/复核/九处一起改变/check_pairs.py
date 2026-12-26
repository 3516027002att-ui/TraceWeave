"""Verify linear certificates, including the exact contrast for three-address functions."""
from check_text import *
from itertools import permutations
import math
from functools import reduce
C=list(combinations(range(9),2));T=list(combinations(range(9),3))

def rows():
    sets=[set(tuple(sorted(g)) for g in classes(a)) for a in GRIDS]
    picks=sorted(set.union(*sets))
    one=np.eye(9,dtype=int)
    X=np.array([[1 if i in r else -1 for i in range(9)] for r in picks])
    z=np.vstack((np.zeros((1,9),int),one,-one,X,-X))
    c=np.array([int(t in sets[0])-int(t in sets[1]) for t in picks])
    return z,np.r_[np.zeros(19,dtype=int),c,c],sets
def grid_matrix(tuples):
    return np.array([[(1 if i in t else -1)*(1 if j in t else -1) for i,j in C] for t in tuples],int)

def modulo(M,p=1000003):
    # Nonzero minor mod p proves full rank in characteristic zero.
    a=np.asarray(M,dtype=np.int64).copy()%p
    m,n=a.shape
    k=0;inds=[]
    for col in range(n):
        if k==m:break
        ix=np.where(a[k:,col])[0]
        if not len(ix):continue
        a[[k,k+ix[0]]]=a[[k+ix[0],k]]
        pivot=pow(int(a[k,col]),-1,p)
        a[k]=(a[k]*pivot)%p
        a[k+1:]=(a[k+1:]-a[k+1:,col,None]*a[k])%p
        inds.append(col);k+=1
    return inds

def certificate(A,entry,left=False):
    import sympy as sp
    r=entry['rank']
    pr,pc=entry['pivot_rows'],entry['pivot_cols']
    assert r==len(pr)==len(pc)
    w=A[np.ix_(pr,pc)]
    assert len(modulo(w))==r or sp.Matrix(w).det()!=0
    B=A.T if left else A
    basis=np.asarray(entry['row_dependency_basis' if left else 'nullspace_basis'],dtype=object)
    assert basis.shape==(B.shape[1]-r,B.shape[1])
    for v in basis:
        assert all(type(x)==int for x in v)
        assert reduce(math.gcd,v)==1 and next(x for x in v if x)!=0
    assert not (B.astype(object)@basis.T).any()
    assert len(modulo(basis))==len(basis)
    return r

def exact_minors(A):
    # All determinants checked as integer sums; no floating-point SVD.
    G=A.T@A
    out=[]
    for k in range(1,5):
        S=np.array(list(combinations(range(36),k)))
        det=np.zeros(len(S),dtype=np.int64)
        for pi in permutations(range(k)):
            s=(-1)**sum(pi[i]>pi[j] for i,j in combinations(range(k),2))
            det+=s*G[S,S[:,pi]].prod(1)
        assert det.min()>0
        out.append([len(S),int(det.min())])
    return out

def labels(z):
    one={'1':np.ones(len(z),int)}
    for k in (1,2):
        for i in range(9):one['z%d'%i+('^2' if k==2 else '')]=z[:,i]**k
    out=[one.copy()]
    for i,j in C:one['z%d*z%d'%(i,j)]=z[:,i]*z[:,j]
    out.append(one.copy())
    for i,j in permutations(range(9),2):one['z%d*z%d^2'%(i,j)]=z[:,i]*z[:,j]**2
    for i,j in C:one['z%d^2*z%d^2'%(i,j)]=(z[:,i]*z[:,j])**2
    out.append(one.copy())
    for i,j,k in T:one['z%d*z%d*z%d'%(i,j,k)]=z[:,i]*z[:,j]*z[:,k]
    out.append(one.copy())
    return out

def unique_check():
    for n in ('成对核算前','成对复算封存','登记'):verify(ROOT/(n+'.json'))
    raw=read(ROOT/'成对复算/result.json')
    z,v,sets=rows()
    out={}
    for key,ts in zip(['first_arrangement','union','all_combinations'],[sorted(sets[0]),sorted(set.union(*sets)),T]):
        entry=raw['part1_pair_models']['matrices'][key]
        assert (np.array(entry['row_triples'])==np.array(ts)).all()
        assert (np.array(entry['column_pairs'])==np.array(C)).all()
        A=grid_matrix(ts)
        assert not A.sum(1).any()
        out[key]=certificate(A,entry)
        if key=='union':
            out['minors']=exact_minors(A)
            counts=raw['union_subset_analysis']['by_column_count']
            for k,(m,det) in enumerate(out['minors'],1):
                assert counts[str(k)]==dict(subsets_total=m,rank_deficient_count=0,strict_positive_null_count=0)
    meta=raw['ternary_matrices']
    assert np.array_equal(z,meta['row_order_z'])
    names=labels(z)
    out['first_order']=len(modulo(np.column_stack(list(names[0].values()))))
    for kind,d in zip(['jia','yi','bing'],names[1:]):
        assert list(d)==meta['column_labels'][kind]
        M=np.column_stack(list(d.values()))
        out[kind]=certificate(M,meta['matrices'][kind],True)
    assert out['bing']==len(z)-1
    # Any function of a triple is constant on each of that triple's fibres.
    for cols in T:
        sums=Counter()
        for t,c in zip(z[:,cols],v):sums[tuple(t)]+=int(c)
        assert set(sums.values())=={0}
    assert sum(abs(v))==24 and (v[:19]==0).all()
    # A product on four coordinates can produce the entire missing degree of freedom.
    sig=[(list(cols),int(v@np.prod(z[:,cols],axis=1))) for cols in combinations(range(9),4)]
    ex=[(a,b) for a,b in sig if b]
    assert ex
    out.update(w=v.tolist(),nonzero4=len(ex),quadruples=[[a,b] for a,b in sig],first_example=list(ex[0]))
    print({k:c for k,c in out.items() if k not in ('w','quadruples')})
    return out
if __name__=='__main__':cli(unique_check)
