"""Re-use first sealed anonymization. Independent task; no score input."""
from pathlib import Path
import sys
import job as base
D,P,d,j,sha=base.D,base.P,base.d,base.j,base.sha
plan,spec,seal=D/'sum.md',D/'sum.txt',D/'sum.lock.json'
def check():
    assert sha(base.lock)=='721f0d898a927faaa1a04615dcbe314428b56ec22cd232c44aed91676351210f'
    base.check()
    return {p.name:sha(p)for p in (Path(__file__),base.lock,base.anon,plan,spec)}
if __name__=='__main__':
    assert __debug__
    meta=check()
    if sys.argv[1:]==['seal']:
        assert not seal.exists()
        d.write(seal,dict(utc=d.utc(),files=meta))
        print(sha(seal))
    else:
        assert d.read(seal)['files']==meta
        mode,num=sys.argv[1:3]
        assert num in ('1','2')
        dest=P/('和差回指程序'+num)
        j.SPEC,j.PLAN=spec,plan
        if mode=='ask'and len(sys.argv)==3:
            if num=='2':
                r=d.read(P/'和差回指程序1/run.json')
                assert not r['outputs'] and not r['stdout_bytes']and r['exit']
            j.ask(dest)
        elif mode=='run'and len(sys.argv)==4:j.run(dest,sys.argv[3])
        else:raise ValueError(mode)
