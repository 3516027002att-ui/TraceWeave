"""Frozen anonymous assignment problem. Receiving code and running it are separate."""
from pathlib import Path
import sys,json,csv
F=Path(__file__).resolve().parent
P=F.parent
sys.path.insert(0,str(P))
import cue_job as j
d=j.d
sha=j.digest
j.SPEC=F/'spec.txt'
j.PLAN=F/'plan.md'
tab=P/'三套段号.tsv'
scores=P/'后读地址程序1/output/cues.json'
groups=F/'groups.json'
seal=F/'seal.json'
def inputs():
    assert sha(scores)=='75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6'
    return {'scores.json':scores,'groups.json':groups}
j.inputs=inputs
def addresses():
    assert sha(tab)=='d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141'
    with tab.open(encoding='utf-8-sig')as f:
        return list(csv.DictReader(f,delimiter='\t'))
def grouping():
    buckets={}
    v=[]
    for i,r in enumerate(addresses()):
        assert int(r['global'])==i
        b=buckets.setdefault((r['doc'],r['p']),{})
        v.append(b.setdefault(r['rid'],len(b)))
    assert len(buckets)==408 and len(v)==637
    return v
def paths():
    a=[Path(__file__),j.PLAN,j.SPEC,tab,P/'原件逐处.json',P/'原件范围.json',P/'后读地址复核.json',
       P/'cue_job.py',P/'dispatch_fifty.py',P/'return_code.py',j.B/'dispatch.py',*inputs().values()]
    for r in d.read(P/'原件范围.json').values():
        p=P/r['path']
        assert p.resolve().parent in {P/'取材',P/'前两类补取',P/'后三类补取'} and sha(p)==r['sha']
        a.append(p)
    return {p.relative_to(P.parent).as_posix():sha(p)for p in a}
def check():
    assert d.read(seal)['files']==paths() and d.read(groups)==grouping()
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:
        assert not seal.exists() and not groups.exists()
        d.write(groups,grouping())
        d.write(seal,dict(utc=d.utc(),files=paths()))
        check()
        print('sealed',sha(seal))
    else:
        check()
        mode,num=sys.argv[1:3]
        assert num in ('1','2')
        dest=P/('漏名程序'+num)
        if mode=='ask' and len(sys.argv)==3:
            if num=='2':
                old=d.read(P/'漏名程序1/run.json')
                assert not old['outputs']and not old['stdout_bytes']and old['exit']
            j.ask(dest)
        elif mode=='run'and len(sys.argv)==4:j.run(dest,sys.argv[3])
        else:raise ValueError(mode)
