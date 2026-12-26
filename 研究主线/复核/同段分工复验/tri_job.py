"""Separate table operations. XML stays local. Only the program specification is sent."""
import sys
from pathlib import Path
import cue_job as j
D=j.D
name='三表方向'
pin=D/(name+'读前.json')
j.PLAN=D/(name+'前.md')
j.SPEC=D/(name+'.txt')
def inputs():
    out={'w17.xml':D/'取材/w17.xml','w19.xml':D/'后三类补取/w19.xml','u03.xml':D/'前两类补取/u03.xml'}
    assert [j.digest(p)for p in out.values()]==['da143640565ec67fe9327546364c7bb7b892d0b49c09331b3f3d5970757f7e34',
    '157052ed05d37ae36c275e19a9a1948ce56ee3b15cfcbfee7f4c198851aabeae','790cd2b10cf6afb6c50d5f88d64e9bda6a5b0429fa91bdb19dcb072fd8cbacd0']
    return out
j.inputs=inputs
def pins():
    docs=[Path(__file__),D/'cue_job.py',j.PLAN,j.SPEC,D/'return_code.py',D/'dispatch_fifty.py',j.B/'dispatch.py']
    return {'docs':{p.relative_to(D.parent).as_posix():j.digest(p)for p in docs},'inputs':{k:j.digest(p)for k,p in inputs().items()}}
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:
        j.d.write(pin,dict(when=j.d.utc(),hash=pins()))
        print('sealed')
    else:
        assert j.d.read(pin)['hash']==pins()
        mode,n=sys.argv[1:3]
        assert n in ['1','2']
        folder=D/(name+'程序'+n)
        if mode=='ask' and len(sys.argv)==3:
            if n=='2':
                prior=j.d.read(D/(name+'程序1')/'run.json')
                assert not prior['outputs'] and not prior['stdout_bytes'] and prior['exit']
            j.ask(folder)
        elif mode=='run' and len(sys.argv)==4:j.run(folder,sys.argv[3])
        else:raise SystemExit('seal | ask N | run N accepted_sha256')
