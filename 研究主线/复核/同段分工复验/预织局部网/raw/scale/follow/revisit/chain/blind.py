"""Outer launcher and verification only."""
from collect import *
import isolated
def bundle(m):
    v=read(J/'states.json')['seal']['records'][m];h,plan=setup()
    f=g.folder(m)/'tokenizer.json'
    assert sha(f)==plan['models'][m]['tokenizer']
    code={'scan.py':J/'scan.py'}
    inputs={'input.txt':J/(h+'.txt'),'tokenizer.json':f}
    files={k:(cache/m/h/k,q)for k,q in v['files'].items()}
    return code,inputs,files,'scan.py',[],{'scores.json'},sha(J/'method.json')
def lock(write):
    check()
    files=[J/'states.json',J/'reader_spec.md',J/'blind.py',J/'scan.py',X/'isolated.py']
    rec={p.name:sha(p)for p in files}
    if write:put(J/'method.json',dict(utc=g.now(),pins=rec))
    assert rec==read(J/'method.json')['pins']
def go(tag=None):
    if tag:assert not (J/'judged.json').exists()
    lock(tag and not (J/'method.json').exists())
    out={}
    for m in models:
        params=bundle(m);base=J/'proposals'/m
        if tag and not(base/'seal.json').is_file():
            isolated.launch(base,tag,cache,*params)
        z=isolated.verify(base,*params)
        out[m]=dict(seal=sha(base/'seal.json'),scores=sha(z/'scores.json'))
    f=J/'blind.json'
    v=dict(method=sha(J/'method.json'),out=out)
    if tag:put(f,dict(utc=g.now(),proof=v))
    assert read(f)['proof']==v
    print(sha(f))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['check']:go()
    elif len(sys.argv)==3 and sys.argv[1]=='run':go(sys.argv[2])
    else:raise ValueError()
