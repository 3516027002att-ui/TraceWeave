"""Reuse the two reviewed runners for code and isolated execution, without tokenizer input."""
from pathlib import Path
import sys,json
import swap_job as base

job=base.job
D=base.D
prefix='统一排名'
job.PLAN=D/(prefix+'前.md')
job.SPEC=D/(prefix+'.txt')
def inputs():
    x=base.inputs()
    del x['tokenizer.json']
    return x
job.inputs=inputs
def verify():
    assert job.digest(D/'swap_job.py')=='e43f4dd0914d214924a716245be55fc68c238bec3f0a3a316e803a5ac56652e3'
    assert job.digest(D/'同词换位复核.json')=='c28793182fa110653a05ad322e3ae0172c43ba57351734f67e47c0dc3661c096'
    return base.verify()|{p.name:job.digest(p)for p in (Path(__file__),D/'同词换位复核.json')}

if __name__=='__main__':
    assert __debug__
    file=D/(prefix+'读前.json')
    if sys.argv[1:]==['seal']:
        inputs()
        with file.open('x',encoding='utf8')as f:
            json.dump(dict(when=job.d.utc(),hash=verify()),f,ensure_ascii=False,indent=1)
        print('sealed')
    else:
        assert job.d.read(file)['hash']==verify()
        assert sys.argv[2] in ('1','2')
        dest=D/(prefix+'程序'+sys.argv[2])
        if sys.argv[1]=='ask' and len(sys.argv)==3:
            if sys.argv[2]=='2':
                prev=job.d.read(D/(prefix+'程序1')/'run.json')
                assert not prev['outputs'] and (prev['exit'] or prev.get('issue') or prev.get('aborted'))
            job.ask(dest)
        elif sys.argv[1]=='run' and len(sys.argv)==4:job.run(dest,sys.argv[3])
        else:raise SystemExit('seal | ask N | run N accepted_sha256')
