"""Run an explicitly reviewed dsh file in a fresh directory of public score copies."""
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, hashlib, shutil, tempfile, time, subprocess
import psutil
from dispatch_fifty import JOBS, files, HERE, digest

def now():
    return datetime.now(timezone.utc).isoformat()

def review(key, trial, expected):
    label, _, _, outputs = JOBS[key]
    job=HERE/(label+'程序'+str(trial))
    code=outputs[0]
    src=job/code
    run=json.loads((job/'run.json').read_bytes())
    assert (run['provider'], run['endpoint'], run['model']) == (
        'opencode-free', 'https://opencode.ai/inference/go/v1', 'deepseek-v4.1-flash')
    assert run['exit']==0 and not run.get('aborted') and not run.get('issue')
    assert run['outputs']=={code:expected} and digest(src)==expected and not src.is_symlink()
    assert digest(job/'task.txt')==run['files']['task.txt']
    inputs=files()
    sha={name:digest(path) for name,path in inputs.items()}
    assert run['verify_inputs']==sha
    assert run['files']['audit_'+key+'50.py']==digest(HERE/('audit_'+key+'50.py'))
    assert psutil.virtual_memory().available>=1300*2**20
    dest=job/'output'
    dest.mkdir(exist_ok=False)
    report=dict(start=now(), code=expected, inputs=sha, run_sha=digest(job/'run.json'),
                verifier=digest(HERE/('audit_'+key+'50.py')), launcher=digest(Path(__file__)),
                maximum_MiB=0,minimum_free_MiB=psutil.virtual_memory().available>>20,limit_MiB=250,seconds=120)
    with tempfile.TemporaryDirectory(prefix='ledger50_') as work:
        w=Path(work)
        for name,path in {code:src,**inputs}.items():
            shutil.copyfile(path,w/name)
            assert digest(w/name)==digest(path)
        started=time.monotonic()
        with (dest/'stdout.txt').open('xb') as log, (dest/'stderr.txt').open('xb') as errs:
            env={k:v for k,v in os.environ.items() if k.upper() in ('SYSTEMROOT','WINDIR')}
            proc=subprocess.Popen([sys.executable,'-I','-S','-B','-X','utf8',code],
                    cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=errs,env=env,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            child=psutil.Process(proc.pid)
            try:
                while proc.poll() is None:
                    try:
                        info=child.memory_info()
                        report['maximum_MiB']=max(report['maximum_MiB'],getattr(info,'peak_wset',info.rss)/2**20)
                    except psutil.NoSuchProcess:
                        break
                    report['minimum_free_MiB']=min(report['minimum_free_MiB'],psutil.virtual_memory().available>>20)
                    if (time.monotonic()-started>120 or report['minimum_free_MiB']<1100
                        or report['maximum_MiB']>250):
                        report['aborted']='resource'
                        break
                    time.sleep(.02)
            finally:
                if proc.poll() is None:proc.terminate()
                report.update(exit=proc.wait(timeout=5),duration=time.monotonic()-started)
        report.update(input_ok=all(digest(w/k)==v and digest(inputs[k])==v for k,v in sha.items()),
                      source_ok=digest(w/code)==expected, end=now(), outputs={},
                      extra=sorted({f.name for f in w.iterdir()}-set(inputs)-set(outputs)))
        for k in outputs[1:]:
            if (w/k).is_file() and not (w/k).is_symlink():
                shutil.copyfile(w/k,dest/k)
                report['outputs'][k]=digest(dest/k)
    for k in ('stdout.txt','stderr.txt'):
        if not (dest/k).stat().st_size:
            (dest/k).unlink()
    with (dest/'receipt.json').open('x',encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=1)
    print(report)
    assert report['exit']==0 and not report.get('aborted') and report['input_ok'] and report['source_ok']
    assert not report['extra'] and set(report['outputs'])==set(outputs[1:])
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in JOBS
    review(sys.argv[1],int(sys.argv[2]),sys.argv[3])
