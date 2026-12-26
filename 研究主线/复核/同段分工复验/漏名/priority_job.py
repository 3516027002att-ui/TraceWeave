"""Anonymous input built from verified shortlists. No deployment or inference."""
from pathlib import Path
import sys
from job import F,P,d,j,sha,seal,grouping,groups
pin=F/'priority.lock.json'
j.PLAN=F/'priority.md'
j.SPEC=F/'priority.txt'
anon=F/'anon.json'
def build():
    assert sha(seal)=='dd930bc96e510b89de903c489b1987c6477a865ba9df03636a6aaee8f72f0040'
    for name,old in d.read(seal)['files'].items():
        assert sha(P.parent/name)==old,name
    assert d.read(groups)==grouping()
    packet=P/'漏名程序1/output/cues.json'
    assert sha(packet)=='e73d68712ff2abccae862228d974987c79e3175975f736595eca2d885bb043ae'
    g=d.read(F/'groups.json')
    entries=[]
    i=0
    for _,_,variants in d.read(packet):
        n=len(variants[0][1][0])
        r=len(variants[0][0])
        entries.append([n,g[i:i+r],[v[0]for v in variants]])
        i+=r
    assert len(entries)==408 and i==len(g)==637
    return entries
def inputs():
    assert d.read(anon)==build()
    return {'anon.json':anon}
j.inputs=inputs
def files():
    paths=[Path(__file__),F/'job.py',F/'plan.md',j.SPEC,j.PLAN,anon,seal,Path(j.__file__),P/'return_code.py',P/'dispatch_fifty.py',j.B/'dispatch.py']
    return {p.name:sha(p)for p in paths}
def verify():
    assert d.read(pin)['hashes']==files()
    inputs()
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:
        d.write(anon,build())
        d.write(pin,dict(utc=d.utc(),hashes=files()))
        verify()
        print(sha(pin))
    else:
        verify()
        mode,num=sys.argv[1:3]
        assert num in ('1','2')
        dest=P/('漏项权重程序'+num)
        if mode=='ask'and len(sys.argv)==3:
            if num=='2':
                old=d.read(P/'漏项权重程序1/run.json')
                assert not old['outputs']and not old['stdout_bytes']and old['exit']
            j.ask(dest)
        elif mode=='run'and len(sys.argv)==4:j.run(dest,sys.argv[3])
        else:raise ValueError(mode)
