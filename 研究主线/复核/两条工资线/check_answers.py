"""Recompute conditional directions, group margins and energy by orthogonal contrasts."""
from check_text import *
sys.path.insert(0,str(ROOT.parent))
from check_choice_arrays import index,validate_scores,check_val
EQ=1e-8
NEAR=1e-4
# Four corners 00,01,10,11. H and G contrasts, then residual interaction.
P=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]],float)*.25

def split(x):
    # c q corner features. Each RMS energy includes the same interaction.
    proj=P@x
    power=np.square(proj).sum(axis=-1)
    return 4*(power[:,:,:2]+power[:,:,2:]),proj

def importance(energy):
    diff=energy[:,:,0]-energy[:,:,1]
    win=diff*np.tile([1,-1],8)
    paired=(win>EQ).reshape(3,8,2).all(axis=2)
    return dict(pairs=paired.astype(int).tolist(),margins=win.tolist(),near=int(np.sum((abs(win)>EQ)&(abs(win)<NEAR))),
                direct=paired[:,:2].sum(axis=1).tolist(),at5=paired[:,2:4].sum(axis=1).tolist())

def summary(k,proposed):
    assert [x[:2] for x in proposed]==[[c,q] for c in range(3) for q in range(16)]
    lp=index(k,'lp').reshape(3,4,16,3)
    s=(lp[...,1]-lp[...,2]).transpose(0,2,1)
    s[:,[6,7,10,11,14,15]]*=-1
    e,w=split(s[...,None])
    w=w[...,0]
    target=np.arange(16)%2
    relevant=w[:,np.arange(16),target]
    nuisance=w[:,np.arange(16),1-target]
    p=2*(relevant-abs(w[:,:,2]))
    m=2*relevant-abs(nuisance+w[:,:,2])-abs(nuisance-w[:,:,2])
    # A single threshold must reject the maximum negative and allow the minimum positive.
    grids=s.reshape(3,16,2,2).copy()
    grids[:,1::2]=grids[:,1::2].transpose(0,1,3,2).copy()
    positive=grids[:,:,0].min(axis=-1)
    negative=grids[:,:,1].max(axis=-1)
    check_val(m,positive-negative)
    check_val(p,(grids[:,:,0]-grids[:,:,1]).min(axis=-1))
    check_val(m,2*(relevant-np.maximum(abs(w[:,:,2]),abs(nuisance))))
    assert np.array_equal(m>EQ,(p>EQ)&(2*(relevant-abs(nuisance))>EQ))
    signs=np.array([[1,1,-1,-1],[1,-1,1,-1]]*8)
    signs[8:12,:]=-1
    signs[12:,:]=1
    raw=s*signs
    ok=raw>EQ
    claim=lambda pos:np.array([r[pos] for r in proposed])
    err=[check_val(s.reshape(48,4),claim(2)),check_val(m.ravel(),claim(3)),
         check_val(p.ravel(),claim(4)),check_val(e.reshape(48,2),claim(5))]
    paired=ok.reshape(3,8,2,4)
    caps=positive.reshape(3,4,2,2).min(axis=2)-negative.reshape(3,4,2,2).max(axis=2)
    # The first two pairs are alternative direct wordings. The next two are complementary.
    control_changes=(np.any(s[:,8:]>EQ,axis=2)&np.any(s[:,8:]< -EQ,axis=2))
    controls=dict(correct=ok[:,8:].sum(axis=(1,2)).tolist(),flips=control_changes.sum(axis=1).tolist(),
                  all=(ok[:,8:]).all(axis=2).sum(axis=1).tolist())
    result=dict(components=w.tolist(),s=s.tolist(),untuned_full=paired.all(axis=(2,3)).astype(int).tolist(),
                physical=paired[:,:4,:,1].all(axis=2).astype(int).tolist(),
                reversed=paired[:,:4,:,2].all(axis=2).astype(int).tolist(),
                original_sum=ok[:,:8].sum(axis=(1,2)).tolist(),controls=controls,common=caps[:,:2].tolist(),
                m=m[:,:8].tolist(),p=p[:,:8].tolist(),sens=importance(e),layers={},
                loose=(p[:,:8]>EQ).sum(axis=1).tolist(),strict=(m[:,:8]>EQ).sum(axis=1).tolist(),
                near={x:int(np.sum((np.abs(z)>EQ)&(np.abs(z)<NEAR))) for x,z in [('scores',s),('joint',m[:,:8]),('partial',p[:,:8])]})
    layers=read(ROOT/'执行'/k/'000.json')['layers']
    for layer in layers:
        v=index(k,layer)[:,::3]
        a=v.reshape(3,4,16,-1).transpose(0,2,1,3)
        ve,_=split(a)
        if not layer:assert np.all(ve==0)
        measured=np.array([r[6][str(layer)] for r in proposed])
        err.append(check_val(ve.reshape(48,2),measured))
        result['layers'][str(layer)]=importance(ve)
        if layer==layers[2]:
            print(k,'middle',result['layers'][str(layer)]['pairs'][0][:4])
    result['maxerror']=max(err)
    print(k,'full text pairs',result['untuned_full'][0][:4],result['physical'][0],result['reversed'][0],
          'local/global',result['loose'],result['strict'],'score pairs',result['sens']['pairs'][0][:4],controls)
    return result

def audit():
    validate_scores()
    claim=read(ROOT/'算分/scores.json')
    return {k:summary(k,claim[k]) for k in MODELS}
if __name__=='__main__':
    cli(audit)
