"""Minimal input for the second program. Check cached file digests first."""
import sys
from pathlib import Path
V=Path(__file__).resolve().parent
P=V.parent
sys.path.insert(0,str(P))
import cue_job as j
d,sha=j.d,j.digest
j.SPEC,j.PLAN=V/'contrast.txt',V/'contrast.md'
seal=V/'contrast.lock.json'
packet=V/'contrast.json'
def paths():
    assert sha(V/'seal.json')=='4dbdb060b8b42251f4b93fb5d9072ad8a7e024045a0ad36331331603ab55b49c'
    assert sha(V/'scores.json')=='53e258ee2aa7d4794db0fea791673c3b49a1a98810a9779d9de19f7b7cb53bc4'
    files=[j.SPEC,j.PLAN,Path(__file__),V/'seal.json',V/'cases.json',V/'score.py',V/'scores.json',Path(j.__file__),P/'dispatch_fifty.py',P/'return_code.py',j.B/'dispatch.py']
    for k in ('qwen','dec','bloom','smol'):
        guard=V/(k+'.guard.json')
        rec=d.read(guard)
        assert rec['status']=='ok' and rec['seal']==sha(V/'seal.json')
        files.append(guard)
        for name,expected in rec['files'].items():
            assert sha(V/name)==expected
            files.append(V/name)
    return {f.relative_to(P.parent).as_posix():sha(f)for f in files}
def make():
    import numpy as np
    rows=d.read(V/'cases.json')['design']
    out=[]
    for k in ('qwen','dec','bloom','smol'):
        p=d.read(V/(k+'.input.json'))['rows']
        with np.load(V/(k+'.states.npz'),allow_pickle=False)as seq:
            layers=[]
            for name in ('h0','h12'):
                h=seq[name]
                layers.append([[x,y,-1 if tag=='D'else z,h[p[i][-1]].tolist()]for tag,x,y,z,i in rows if tag in 'DS'])
            out.append(layers)
    return out
def inputs():
    assert sha(packet)==d.read(seal)['packet']
    return {'in.json':packet}
j.inputs=inputs
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:
        assert not seal.exists()and not packet.exists()
        pins=paths()
        d.write(packet,make())
        d.write(seal,dict(utc=d.utc(),files=pins,packet=sha(packet)))
        print(sha(seal),sha(packet))
    else:
        assert d.read(seal)['files']==paths()
        mode,num=sys.argv[1:3]
        assert num in ('1','2')
        dest=P/('符号分工程序'+num)
        if mode=='ask'and len(sys.argv)==3:
            if num=='2':
                prev=d.read(P/'符号分工程序1/run.json')
                assert not prev['outputs']and not prev['stdout_bytes']and prev['exit']
            j.ask(dest)
        elif mode=='run'and len(sys.argv)==4:j.run(dest,sys.argv[3])
        else:raise ValueError(mode)
