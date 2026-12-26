"""Compare blind output vs independently programmed readouts, no reference keys."""
from batch import *
import numpy as np
from cross_job import inputs
def check():
    x=B/'cross1';y=x/'adapted';w=y/'output'
    r=read(x/'run.json');link=read(y/'run.json');z=read(w/'receipt.json')
    assert r['inputs']=={k:sha(v)for k,v in inputs().items()}
    assert r['provider']=='opencode-free' and r['endpoint']=='https://opencode.ai/inference/go/v1'and r['model']=='deepseek-v4.1-flash'
    assert not r['exit']and not r['extra']and not r.get('aborted')and r['files']['cross.txt']==sha(B/'cross.txt')
    assert link['original']==sha(x/'run.json')and link['adapter']==sha(B/'cross_adapter.py')
    assert z['run']==sha(y/'run.json')and z['source']==sha(x/'cue.py')==sha(y/'cue.py')==r['outputs']['cue.py']
    assert not z['exit']and z['unchanged']and not z['extra']and z['inputs']==link['inputs']and z['output']==sha(w/'cues.json')
    finish('base',False)
    rows=read(w/'cues.json');assert len(rows)==12
    errors=np.zeros(3);n=0;covered=0;max_abs=0
    for j,out in enumerate(rows):
        m=K[j%4];h=r['inputs']['u%d.txt'%(j//4)]
        o=obs('base',m)/h
        assert link['inputs'][f'x{j}.npz']==sha(o/'observations.npz')
        assert read(o/'output.json')['offsets']==read(y/f'o{j}.json')and sha(y/f'o{j}.json')==link['inputs'][f'o{j}.json']
        d=dest('base',m)/h
        L=read(d/'read.json')['spans']
        I=[i for i,v in enumerate(L)if v[2]=='num']
        assert out['spans']==[L[i][:2]for i in I]
        with np.load(d/'read.npz',allow_pickle=False)as f:
            rows_=dict(zip(f['T'],range(len(f['T']))));a=f['a12'];b=f['h12'];c=f['word']
        for ia,(t,values)in enumerate(zip(I,out['rows'],strict=True)):
            if not values:
                assert not ia or L[t][3]==0;continue
            assert len(values)==ia
            jx=rows_[L[t][3]-1];covered+=1
            for i,p in zip(I[:ia],values,strict=True):
                if p is None:assert L[i][4]>=L[t][3];continue
                assert L[i][4]<L[t][3]
                e=abs(np.array(p)-[a[jx,i],b[jx,i],c[t,i]])
                errors=np.maximum(errors,e);n+=1
    print('triples',n,errors)
    assert max(errors)<1e-11
    return dict(source=sha(Path(__file__)),sealed=sha(B/'complete.json'),code=sha(x/'cue.py'),run=sha(w/'receipt.json'),triples=n,num_target=covered,maximum=errors.tolist())
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    res=check();p=B/'cross_checked.json'
    if sys.argv[1]=='write':put(p,res)
    assert read(p)==res
