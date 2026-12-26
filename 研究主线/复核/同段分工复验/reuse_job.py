"""Keep addresses and risk flags outside the unsupervised neighbor computation."""
from pathlib import Path
import sys,json
import cue_job as job
D=job.D
prefix='允许复用'
job.PLAN=D/(prefix+'前.md')
job.SPEC=D/(prefix+'.txt')
def inputs():
    paths={'old.json':D/'自动选词程序1/output/cues.json','sims.json':D/'三处同源程序1/output/cues.json'}
    for p,v in zip(paths.values(),['e6a91c570df99af717be88d52cf63abfcb53ff6f2398cb4da8cfbc3446cbdc30',
                'cd2e77c4413dee1afc63582ae66776ad3042e2e0eb062aa25ddac93578577fa2'],strict=True):
        assert not p.is_symlink() and job.digest(p)==v
    return paths
job.inputs=inputs
def verify():
    assert job.digest(D/'cue_job.py')=='64f8737c5454521fac5e9858341a793c6d6931c732e0af531b11df399f0054a0'
    assert job.digest(D/'三处同源复核.json')=='3573e043a36fb019f3765a7ad4c93d72964eeaa0997704ef50e75fec70ea73b5'
    assert job.digest(D/'同源配对复核.json')=='7bdce5a25adac30f7e8ae139c4c5bd1d5860ee5c30e2c7d9ae587125cabfeb9c'
    return {p.name:job.digest(p)for p in [Path(__file__),job.PLAN,job.SPEC,D/'cue_job.py',
                D/'dispatch_fifty.py',job.B/'dispatch.py',D/'return_code.py',D/'三处同源复核.json',
                D/'同源配对复核.json',D/'三处同文前.md',D/'自动选词复核.json',D/'材料封存.json']}
if __name__=='__main__':
    assert __debug__
    f=D/(prefix+'读前.json')
    if sys.argv[1:]==['seal']:
        inputs()
        with f.open('x',encoding='utf8') as stream:
            json.dump(dict(when=job.d.utc(),hash=verify()),stream,ensure_ascii=False,indent=1)
        print('sealed')
    else:
        assert job.d.read(f)['hash']==verify()
        assert sys.argv[2]in ('1','2')
        dest=D/(prefix+'程序'+sys.argv[2])
        if sys.argv[1]=='ask' and len(sys.argv)==3:
            if sys.argv[2]=='2':
                prev=job.d.read(D/(prefix+'程序1')/'run.json')
                assert not prev['outputs'] and (prev['exit'] or prev.get('issue') or prev.get('aborted'))
            job.ask(dest)
        elif sys.argv[1]=='run' and len(sys.argv)==4:job.run(dest,sys.argv[3])
        else:raise SystemExit('seal | ask N | run N accepted_sha256')
