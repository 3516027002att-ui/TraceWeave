"""Pre-register the two readouts and isolate the code-only task."""
from pathlib import Path
import sys,json
import cue_job as job
D=job.D
prefix='三处同源'
job.PLAN=D/(prefix+'前.md')
job.SPEC=D/(prefix+'.txt')
old_inputs=job.inputs
def inputs():
    paths=old_inputs()
    old=D/'自动选词程序1'/'output'/'cues.json'
    assert not old.is_symlink() and job.digest(old)=='e6a91c570df99af717be88d52cf63abfcb53ff6f2398cb4da8cfbc3446cbdc30'
    return dict(paths,**{'old.json':old})
job.inputs=inputs
def verify():
    assert job.digest(D/'cue_job.py')=='64f8737c5454521fac5e9858341a793c6d6931c732e0af531b11df399f0054a0'
    assert job.digest(D/'统一排名复核.json')=='cbfcc2db893b233503bbefbf0662c4907a0d4464ece84f94c36d1acb392357ac'
    return {p.name:job.digest(p)for p in [Path(__file__),job.PLAN,job.SPEC,D/'cue_job.py',
                D/'dispatch_fifty.py',job.B/'dispatch.py',D/'return_code.py',D/'统一排名复核.json',
                D/'同词换位复核.json',D/'自动选词复核.json',D/'材料封存.json']}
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
