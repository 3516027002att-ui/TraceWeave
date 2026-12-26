"""Verify directed recall using the original text only, independently of the scorer."""
from check_words import load,check,summarize,run,np,P
from itertools import product

def centered(x):
    a=x.astype('float64')
    # Average pairwise differences, avoiding a fake nonzero common row.
    a=(a[:,None]-a[None,:]).mean(1)
    assert np.isfinite(a).all()
    norms=np.linalg.norm(a,axis=1,keepdims=True)
    return a/np.where(norms==0,1.,norms)

def fusion(a,b):
    def reciprocal(x):
        return 1./np.count_nonzero(x[:,:,None]>=x[:,None,:]-1e-8,axis=1)
    return summarize(reciprocal(a)+reciprocal(b))

def compare():
    for tag in ('回忆前','回忆实现封存','回忆算分前','回忆算分封存','文字封存','执行封存'):check(tag)
    raw=load('回忆算分/result.json')
    ref=load('文字复算/scores.json')
    txt=load('文字核对.json')
    totals=load('向量核对.json')
    result={}
    assert set(raw)=={'qwen','dec','bloom','smol'}
    for k in raw:
        result[k]={}
        mid='16' if k=='smol' else '12'
        for j in range(2):
            path='执行/%s/%03d'%(k,19*j)
            rec=load(path+'.json')
            assert rec['g']=='%03d'%(19*j)
            ends=np.array([v[-1] for v in rec['refs']])-1
            assert len(ends)==81
            tokens=np.asarray(rec['ids'])[ends]
            budget=dict(nodes=rec['count'],bytes=rec['weight_bytes'],all_nodes=totals[k]['stats']['nodes'])
            with np.load(P/(path+'.npz'),allow_pickle=False) as z:
                act={l:z[l][ends] for l in z.files}
            for w in range(2):
                code=str(2*j+w)
                W=ref[str(j)]['query'][str(w)]
                bm,tri=map(np.array,(W['wb'],W['wc']))
                metrics={'text':txt[code]['wb'],'char':txt[code]['wc'],'text_pair':fusion(bm,tri)}
                captured={}
                for a in (0,2):
                    r=raw[k][str(j)][str(w)][str(a)]
                    qi=9+36*w+a+4*np.arange(9)
                    observed=np.r_[tokens[:9],tokens[qi]].tolist()
                    assert r['tokens']==observed
                    captured[str(a)]=observed
                    for layer,h in act.items():
                        A=centered(h[qi])
                        B=centered(h[:9])
                        x=A@B.T
                        np.testing.assert_allclose(x,r[layer],atol=3e-12,rtol=1e-10)
                        if layer=='0':
                            assert not x.any()
                        tag=('number' if a else 'colon')+layer
                        metrics[tag]=summarize(x)
                        if a==2 and layer==mid:
                            metrics['fused']=fusion(bm,x)
                result[k][code]=dict(metrics=metrics,tokens=captured,counts=budget)
                print(k,code,[(t,len(metrics[t]['wins']),metrics[t]['top3'],metrics[t]['pair'])
                        for t in ('text','char','number'+mid,'colon'+mid,'text_pair','fused')])
        result[k]['shared']={}
        for j in range(2):
            pair=[result[k][str(2*j+w)]['metrics'] for w in (0,1)]
            same={t:sorted(set(pair[0][t]['wins']) & set(pair[1][t]['wins'])) for t in pair[0]}
            new=set(same['number'+mid])-set(same['text'])-set(same['char'])
            result[k]['shared'][str(j)]={'both_wordings':same,'except_text':sorted(new)}
    return result

if __name__=='__main__':run(compare)
