"""Read only published scheduling decisions, without labels, scores or texts."""
from pathlib import Path
import sys,json
import cue_job as job
D=job.D
prefix='同段共享'
job.PLAN=D/(prefix+'前.md')
job.SPEC=D/(prefix+'.txt')
def inputs():
    path=D/'按需后读程序1/output/cues.json'
    assert job.digest(path)=='450fe6577f250151c3f17ff27da49ee85e6f2ccb3d193cc5594694f25db4cd9f'
    return {'plan.json':path}
job.inputs=inputs
def verify():
    pins={'cue_job.py':'64f8737c5454521fac5e9858341a793c6d6931c732e0af531b11df399f0054a0',
        '按需后读复核.json':'daf452058ff0bda4ba6109edb99222063df1b1876b8c3efc43831aa215f960de',
        '后读地址复核.json':'fd1af98f0c52e892b7ff237ddd1561e7dda4dd910318651f6d71eb3bb1bae6a1',
        '后读地址程序1/output/cues.json':'75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6',
        '三套段号.tsv':'d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141'}
    assert all(job.digest(D/k)==h for k,h in pins.items())
    return dict(pins,**{p.name:job.digest(p) for p in [D/'share_job.py',job.PLAN,job.SPEC,
           D/'dispatch_fifty.py',job.B/'dispatch.py',D/'return_code.py',D/'材料封存.json',*inputs().values()]})
if __name__=='__main__':
    assert __debug__
    f=D/(prefix+'读前.json')
    if sys.argv[1:]==['seal']:
        job.d.write(f,dict(when=job.d.utc(),hash=verify()))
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
        elif sys.argv[1]=='run' and len(sys.argv)==4: job.run(dest,sys.argv[3])
        else: raise SystemExit('seal | ask N | run N accepted_sha256')
