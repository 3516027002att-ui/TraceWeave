"""One reviewed local correction. Keep original dsh bytes and its only dispatch receipt."""
from pathlib import Path
import json,sys,time,subprocess,psutil,tempfile,shutil,os
import slate_job as job
from cue_verify import digest,parse
D=job.D
folder=D/'保留早选程序1'

def fixed():
    assert digest(folder/'run.json')=='115d716ac14d38b95d0f82151c60cd1934d440d56871011d8c373a96659dbfa5'
    assert digest(folder/'cue.py')=='f86a5a9dafa68c60c948c823e421419f3ca4b74ff0382a7bef82e639a6114c80'
    assert digest(job.pin)=='3b932db40d3c9761884ba1c28e3a15c5837d8948477eb117bf1cc7963a7664ff'
    assert parse(job.pin)['hash']==job.verify()
    src=(folder/'cue.py').read_bytes()
    assert src.count(b'len(read) != 5')==src.count(b'reads[3] must have length 5')==1
    return src.replace(b'len(read) != 5',b'len(read) != 6').replace(b'reads[3] must have length 5',b'reads[3] must have length 6')

def run():
    patch=fixed()
    r=parse(folder/'run.json')
    assert not r['exit'] and not r.get('aborted') and not r['extra'] and not r['issue']
    inputs=job.inputs()
    assert r['inputs']=={k:digest(v)for k,v in inputs.items()}
    assert {len(row[5][3])for row in parse(inputs['scores.json'])}=={6}
    assert job.j.d.free()>2250
    out=folder/'output'
    out.mkdir(exist_ok=False)
    with (out/'local.py').open('xb')as f:f.write(patch)
    rec=dict(start=job.j.d.utc(),origin='local fix of length check and its message, 5 -> 6',
        run=digest(folder/'run.json'),original=digest(folder/'cue.py'),source=digest(out/'local.py'),
        inputs=r['inputs'],launcher=digest(Path(__file__)),maximum=0,minimum=job.j.d.free(),limit=480,timeout=150)
    with tempfile.TemporaryDirectory(prefix='o1_slate_')as td:
        wd=Path(td)
        for n,p in (inputs|{'cue.py':out/'local.py'}).items():
            shutil.copyfile(p,wd/n)
            assert digest(wd/n)==digest(p)
        env={k:v for k,v in os.environ.items() if k.upper() in ('SYSTEMROOT','WINDIR','TEMP','TMP')}
        tic=time.monotonic()
        proc=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','cue.py'],cwd=wd,env=env,
              stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            child=psutil.Process(proc.pid)
            while proc.poll()is None:
                rec['minimum']=min(rec['minimum'],job.j.d.free())
                try:rec['maximum']=max(rec['maximum'],child.memory_info().peak_wset/2**20)
                except psutil.NoSuchProcess:break
                if time.monotonic()-tic>150 or rec['maximum']>480 or rec['minimum']<1690:
                    rec['aborted']='resource'
                    break
                time.sleep(.01)
        finally:
            if proc.poll()is None:job.j.d.release(proc)
            rec.update(exit=proc.wait(timeout=10),duration=time.monotonic()-tic,end=job.j.d.utc())
        rec['extra']=sorted({p.name for p in wd.iterdir()}-set(inputs)-{'cue.py','cues.json'})
        rec['unchanged']=all(digest(wd/n)==v for n,v in (r['inputs']|{'cue.py':rec['source']}).items())
        if (wd/'cues.json').is_file() and not (wd/'cues.json').is_symlink():
            shutil.copyfile(wd/'cues.json',out/'cues.json')
            rec['output']=digest(out/'cues.json')
    job.j.d.write(out/'receipt.json',rec)
    print({k:rec.get(k) for k in ('exit','duration','minimum','maximum','unchanged','extra','output')})
    assert rec['exit']==0 and rec['unchanged'] and not rec['extra'] and not rec.get('aborted') and rec['output']
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['run']
    run()
