"""Recompute printed tag relations from local publisher metadata only."""
from pathlib import Path
import sys,json
import cue_job as job
D=job.D
prefix='分图核对'
job.PLAN=D/(prefix+'前.md')
job.SPEC=D/(prefix+'.txt')
def inputs():
    paths={'marks.tsv':D/'三套段号.tsv','sims.json':D/'三处同源程序1/output/cues.json'}
    for p,v in zip(paths.values(),['d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141',
                'cd2e77c4413dee1afc63582ae66776ad3042e2e0eb062aa25ddac93578577fa2'],strict=True):
        assert not p.is_symlink() and job.digest(p)==v
    return paths
job.inputs=inputs
def verify():
    pins={'cue_job.py':'64f8737c5454521fac5e9858341a793c6d6931c732e0af531b11df399f0054a0',
        'source_positions.py':'a58efe305517932771382aeda77d19860c685ab5259d9d9fe7a85e6f53196e2e',
        '允许复用复核.json':'0c59f5c9fcaab0699ea52cebe42b44eee31ed7f5951d978ebebdd253f0d5fc01',
        '同源配对复核.json':'7bdce5a25adac30f7e8ae139c4c5bd1d5860ee5c30e2c7d9ae587125cabfeb9c'}
    assert all(job.digest(D/k)==h for k,h in pins.items())
    return dict(pins,**{p.name:job.digest(p)for p in [Path(__file__),job.PLAN,job.SPEC,
           D/'dispatch_fifty.py',job.B/'dispatch.py',D/'return_code.py',D/'材料封存.json',*inputs().values()]})
if __name__=='__main__':
    assert __debug__
    f=D/(prefix+'读前.json')
    if sys.argv[1:]==['seal']:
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
