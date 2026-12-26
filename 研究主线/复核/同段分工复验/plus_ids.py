"""Correction with two target IDs and static inputs. No evaluation against the target row."""
from three_only import HERE,FORECAST,TOKENS,BIAS,ROWS,project,save,sha,np,psutil,sys,Path
from collections import Counter

PATCHED=HERE/'已给词号预测.npz'
IDS={9:107775,10:4963}

def patch():
    assert sha(FORECAST)=='2a099f0ca3a3af9b2acf84b50188fb2a9b0d206aff818f85ae1bc9f04d22ccca'
    reference={}
    for i in IDS:
        col=[s[i] for s in TOKENS['joined']]
        counts=Counter([col[0],col[2]])
        counts.subtract([col[1]])
        assert len(+counts)==1 and not -counts and sum(counts.values())==1
        reference[i]=next(iter(+counts))
    assert reference=={9:3960,10:65470}
    with np.load(FORECAST,allow_pickle=False) as data:
        assert set(data['rows'])==set(ROWS) and not set(IDS.values()).intersection(ROWS)
        query=[17,5597]
        selected=sorted([*reference.values(),*IDS.values(),*query])
        Q,K,V,meta=project(selected,query)
        out=dict(**meta,targets=list(IDS.items()),read=selected,base=sha(FORECAST),code=sha(Path(__file__)))
        for name,q in zip(('dot','end'),query,strict=True):
            key='joined_'+name+'_'
            pos=int(data[key+'pos'])
            assert TOKENS['joined'][0][pos]==q
            z=data[key+'az'].copy()
            n=data[key+'an'].copy()
            for i,new in IDS.items():
                for t,sign in [(reference[i],-1),(new,1)]:
                    # Relative to the aligned query's own key, not the whole target row.
                    log_ratio=(Q[q]*(K[t]-K[q])).sum(axis=1)/8+(i-pos)*BIAS
                    m=sign*np.exp(log_ratio)
                    z+=m
                    n+=m[:,None]*V[t]
            assert (z>0).all()
            out[name]=n/z[:,None]
            out[name+'_z']=z
            print(name,'Z relative to self',min(z),max(z))
    return out

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['make'],['check']): raise SystemExit('make | check')
    data=patch()
    save(PATCHED,data,sys.argv[1]=='make')
    print('OK',sha(PATCHED),data['read'],data['tensor_bytes'],'tensor B',
          psutil.Process().memory_info().peak_wset//2**20,'MiB')
