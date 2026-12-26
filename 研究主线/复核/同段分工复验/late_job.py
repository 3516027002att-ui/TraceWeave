"""Sealed code-only observation task. No answer file in the execution directory."""
from pathlib import Path
import sys,json
import cue_job as job
D=job.D
prefix='后读地址'
job.PLAN=D/(prefix+'前.md')
job.SPEC=D/(prefix+'.txt')
def verify():
    pins={'cue_job.py':'64f8737c5454521fac5e9858341a793c6d6931c732e0af531b11df399f0054a0',
        '三处同文复核.json':'63cadb2b68bf911a8bed52656d72dd4aea8a7fef2ab775db16598cd1315a2e5a',
        '分图核对复核.json':'9b24bdb95b74e35aa931c37a027ee2edf5573094844ccaaf5a7070efdc787482',
        '自动选词复核.json':'9d042b2916401088cd2489a45fd77c5ae8ed5d03d9fd4c5038e4b8cf7e3be73e'}
    assert all(job.digest(D/k)==h for k,h in pins.items())
    return dict(pins,**{p.name:job.digest(p)for p in [Path(__file__),job.PLAN,job.SPEC,
           D/'dispatch_fifty.py',job.B/'dispatch.py',D/'return_code.py',D/'材料封存.json',D/'原位续接封存.json']})
if __name__=='__main__':
    assert __debug__
    f=D/(prefix+'读前.json')
    if sys.argv[1:]==['seal']:
        job.inputs()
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
