"""Delegate numerical work on sealed paths only. Review code before local execution."""
from pathlib import Path
import sys
B=Path(__file__).resolve().parent
P=B.parent
sys.path.insert(0,str(P))
import cue_job as j
d,sha=j.d,j.digest
j.SPEC,j.PLAN=B/'cross.txt',B/'design.md'
def inputs():
    seal=B/'seal.json'
    for nm,h in d.read(seal)['pins']['files'].items():assert sha(P.parent/nm)==h
    out={}
    for m,k in enumerate(('qwen','dec','bloom','smol')):
        g=d.read(B/(k+'.guard.json'))
        assert g['status']=='ok' and g['seal']==sha(seal)
        for name,h in g['files'].items():assert sha(B/name)==h
        out['r%d.json'%m]=B/(k+'.input.json')
        out['v%d.npz'%m]=B/(k+'.states.npz')
    return out
j.inputs=inputs
if __name__=='__main__':
    assert __debug__
    mode,num=sys.argv[1:3]
    assert num in ('1','2')
    dest=B/('cross'+num)
    if mode=='ask' and len(sys.argv)==3:
        if num=='2':
            prev=d.read(B/'cross1/run.json')
            assert not prev['outputs']and not prev['stdout_bytes']and prev['exit']
        j.ask(dest)
    elif mode=='run' and len(sys.argv)==4:j.run(dest,sys.argv[3])
    else:raise ValueError(mode)
