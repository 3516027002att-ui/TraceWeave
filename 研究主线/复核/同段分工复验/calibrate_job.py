"""Seal and recompute the derived input without disclosing it to the code author."""
from pathlib import Path
import sys,json
import cue_job as j
D=j.D
name='邻句校准'
j.PLAN=D/(name+'前.md')
j.SPEC=D/(name+'.txt')
pre=D/'校准判据封存.json'
tok=D/'两处方向程序1/output/cues.json'
lock=D/(name+'读前.json')
scores=D/(name+'分数.json')
src={'qwen':D/'邻句干扰结果.json',**{k:D/'邻句三模型'/(k+'.json')for k in ('dec','bloom','smol')}}
def inputs():return {'tokens.json':tok,'scores.json':scores}
j.inputs=inputs
def make():
    assert j.digest(pre)=='77b7ce3a420ace28b8e3e69301645da3535dddf155a01b7583b14ed2dfa05887'
    for k,h in j.d.read(pre)['hash'].items():assert j.digest(D/k)==h
    assert not j.d.read(pre)['prior']
    raw={k:j.d.read(p)['layers']for k,p in src.items()}
    for v in raw.values():
        assert set(v)=={'0','12'}
        for layer in v.values():
            assert set(layer)=={'169','181','186','193','210'}
            assert all(len(x)==16 and all(len(row)==8 for row in x)for x in layer.values())
    return raw
def pins():
    raw=make()
    assert raw==j.d.read(scores)
    docs=[Path(__file__),Path(j.__file__),j.PLAN,j.SPEC,D/'return_code.py',D/'dispatch_fifty.py',j.B/'dispatch.py',
          pre,D/'两处方向读前.json',*src.values()]
    return {'docs':{p.relative_to(D.parent).as_posix():j.digest(p) for p in docs},'inputs':{k:j.digest(p) for k,p in inputs().items()}}
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:
        j.d.write(scores,make())
        j.d.write(lock,dict(when=j.d.utc(),hash=pins()))
        print('sealed')
    else:
        assert j.d.read(lock)['hash']==pins()
        mode,n=sys.argv[1:3]
        assert n in ['1','2']
        folder=D/(name+'程序'+n)
        if mode=='ask' and len(sys.argv)==3:
            if n=='2':
                old=j.d.read(D/(name+'程序1')/'run.json')
                assert not old['outputs'] and not old['stdout_bytes'] and old['exit']
            j.ask(folder)
        elif mode=='run' and len(sys.argv)==4:j.run(folder,sys.argv[3])
        else:raise SystemExit('seal | ask N | run N accepted_sha256')
