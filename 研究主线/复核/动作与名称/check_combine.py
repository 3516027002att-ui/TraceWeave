"""Audit flips from raw two-token log probabilities by averaging original signed margins."""
from check_actscore import *
ORDER=["","i","n","a","in","ia","na","ina","o","oi","on","oa","oin","oia","ona","oina"]
BUDGET=sorted(ORDER,key=lambda j:(len(j),ORDER.index(j)))
def combine():
    for name in ['前两款封存','后两款封存','合算前','合算封存','八份前','合算实现封存','执行封存']:
        verify(ROOT/(name+'.json'))
    merged=read(ROOT/'合算/merged.json')
    reference=read(ROOT/'判读核对.json')
    ids=reference['places']
    train=np.array([m<='2025-03' for m,_ in ids])
    summary={}
    for k in MODELS:
        data=merged[k]
        assert [r[:2] for r in data]==ids
        raw=read_layer(k,'prob',ids)
        signs=np.fromfunction(lambda i,n,a:(-1.)**(i+n+a),(2,2,2))
        entry=summary[k]={}
        for f,s in product(B,B):
            t=raw[:,:,:,f,:,:,s]*signs
            col=entry[str(f)+str(s)]={}
            scores=reference[k]['prob']['scores'][str(f)+str(s)]
            for j,ops in enumerate(ORDER):
                rr=[r[2][16*(2*f+s)+j] for r in data]
                assert all(row[:3]==[f,s,ops] for row in rr)
                keep=tuple(1+'oina'.index(v) for v in ops)
                x=t.mean(axis=keep,keepdims=True)
                # No parity fallback when a score ties. The thresholds are the original ones.
                p=x.reshape(len(t),-1)
                bottom=p.min(axis=1)
                hit=(p>EQ).sum(axis=1)*2**len(ops)
                np.testing.assert_allclose(bottom,[r[3] for r in rr],rtol=1e-11,atol=3e-13)
                assert np.array_equal(hit,[r[4] for r in rr])
                if ops=='ina':
                    np.testing.assert_allclose(p*2,np.array(scores['terms'])[...,3],rtol=1e-11,atol=3e-13)
                if ops=='i':
                    assert np.array_equal(hit/2,scores['exchange']['matches'])
                if ops=='':
                    assert np.array_equal(hit,scores['raw']['matches'])
                passed=hit==16
                col[ops]=dict(versions=2**len(ops),train=int(sum(passed&train)),test=int(sum(passed&~train)),
                              total=int(sum(passed)),n=int(sum(hit)),worst=bottom.tolist(),
                              above=int((bottom>CLOSE).sum()),undecided=int((np.abs(p)<=EQ).sum()))
            eligible=[j for j in BUDGET if col[j]['train']==int(train.sum())]
            chosen=eligible[0] if eligible else None
            col['preference']=dict(chosen=chosen,tests=col[chosen]['test'] if eligible else None)
            if s:
                print(k,f,'total',[(q,col[q]['total']) for q in ('','i','in','ia','na','ina','oina')],
                      'train rule',col['preference'],'min8',round(min(col['ina']['worst']),5))
    return summary
if __name__=='__main__':
    cli(combine)
