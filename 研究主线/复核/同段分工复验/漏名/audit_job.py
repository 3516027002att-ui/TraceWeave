"""Publish only anonymous problem shape to code author. Local receipt after source review."""
from pathlib import Path
import sys
import priority_job as q
d,j,F,P,sha=q.d,q.j,q.F,q.P,q.sha
spec,plan=F/'audit.txt',F/'audit.md'
pin=F/'revisit.lock.json'
def files():
    assert sha(q.pin)=='4391d9721943d18916c61a5b087b1e47bf908114e557e0dc10d433d2bba1a2dd'
    assert sha(q.anon)==d.read(q.pin)['hashes']['anon.json']
    return {p.name:sha(p) for p in [Path(__file__),spec,plan,q.anon,q.pin,Path(q.__file__),F/'job.py',F/'plan.md',Path(j.__file__),P/'return_code.py',P/'dispatch_fifty.py',j.B/'dispatch.py']}
if __name__=='__main__':
    assert __debug__
    q.verify()
    if sys.argv[1:]==['seal']:
        d.write(pin,dict(utc=d.utc(),hashes=files()))
        print(sha(pin))
    else:
        assert d.read(pin)['hashes']==files()
        mode,num=sys.argv[1:3]
        assert num in ('1','2')
        dest=P/('回查位置程序'+num)
        j.PLAN,j.SPEC=plan,spec
        if mode=='ask'and len(sys.argv)==3:
            if num=='2':
                old=d.read(P/'回查位置程序1/run.json')
                assert not old['outputs']and not old['stdout_bytes']and old['exit']
            j.ask(dest)
        elif mode=='run'and len(sys.argv)==4:j.run(dest,sys.argv[3])
        else:raise ValueError(mode)
