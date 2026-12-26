"""Exact finite counterexamples. No model run. Controls reuse only the earlier paired reader."""
from twins import W,Q,score,B,get,put,sha,np,sys
from itertools import combinations,product
from collections import defaultdict,Counter

def evaluate(records,answers):
    groups=defaultdict(list)
    for i,r in enumerate(records):groups[tuple(r)].append(i)
    ceilings={}
    for name,cols in {'identities':(3,4),'fields':(0,1,2),'same':(5,)}.items():
        reps=[Counter(tuple(answers[i][k] for k in cols) for i in g) for g in groups.values()]
        ceilings[name]=sum(max(freq.values())for freq in reps)
    conflicting=[(a,b) for g in groups.values()for a,b in combinations(g,2) if answers[a][3:5]!=answers[b][3:5]]
    return dict(bins=list(groups.values()),caps=ceilings,conflicts=[list(v) for v in conflicting])
def solve():
    Z=list(product([1,-1],repeat=3))
    labels=[(a,b,c,a*b,a*c,b*c)for a,b,c in Z]
    assert np.array_equal(Z,Q) and np.array_equal(labels,W[:,1:7])
    h=[(a,b*c)for a,b,c in Z]
    old=score(np.array(h,dtype='f8'))
    assert old['counts']['plane']==dict(x=4,y=4,z=4,both=8,fields=8,tie=0,sufficient=12)
    assert all(d['cos']==1 for d in old['details']['plane']['rows'].values())
    pairs=[(i,j)for i,j in combinations(range(8),2)if labels[i][3:5]!=labels[j][3:5]]
    edges=[(i,j)for i,j in pairs if (i^j).bit_count()==1]
    assert len(pairs)==24 and len(edges)==12 and all(h[i]!=h[j]for i,j in edges)
    for a,b in pairs:
        codes=[(a if u==b else u,)for u in range(8)]
        assert evaluate(codes,labels)['conflicts']==[[a,b]]
    rows={}
    for bits in range(8):
        keys=[t for t in range(3) if bits&(4>>t)]
        result=evaluate([(*v,*(Z[u][j]for j in keys)) for u,v in enumerate(h)],labels)
        assert result['caps']['same']==8
        assert result['caps']['identities']==result['caps']['fields']==(8 if bits&3 else 4)
        hits=all(any(Z[a][j]!=Z[b][j]for j in keys)for a,b in pairs if h[a]==h[b])
        assert hits==(not result['conflicts'])
        rows[''.join('xyz'[i]for i in keys) or '-']=result
    assert rows['-']['conflicts']==[[0,3],[1,2],[4,7],[5,6]]
    return dict(files={n:sha(B/n)for n in ['collision.py','collision.md','twins.py','twins.json']},
                old=old['counts'],different=len(pairs),local=len(edges),extra=rows)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    r=solve()
    if sys.argv[1]=='write':put('collision.json',r)
    assert r==get('collision.json')
    print(r['old']['plane'],r['extra']['-'],sha(B/'collision.json'))
