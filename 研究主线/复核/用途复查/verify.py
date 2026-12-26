"""Run existing archive checks without writing to the archives or loading any weights."""
from pathlib import Path
import os, sys, time, json, hashlib, subprocess, platform
from datetime import datetime, timezone
import psutil
SUITE={'同一个数的不同用途': [('check_text', '输入'), ('../check_choice_arrays', '向量'), ('check_words', '文字'), ('check_questions', '问题'), ('check_recall', '回忆')], '四个数换职责': [('check_text', '输入'), ('../check_choice_arrays', '向量'), ('pack', '批次来源'), ('check_roles', '职责')], '回指的两个对象': [('check_text', '输入'), ('../check_choice_arrays', '向量'), ('check_form', '关系')]}
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def now():
    return datetime.now(timezone.utc).isoformat()
def main():
    assert __debug__
    root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    out=Path.cwd()/'runs'
    out.mkdir()
    cost={'start':now(),'python':platform.python_version(),'checks':[]}
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    for directory,entries in SUITE.items():
        wd=root/directory
        env['PYTHONPATH']=os.pathsep.join((str(wd),os.environ.get('PYTHONPATH','')))
        for script,name in entries:
            src=wd/(script+'.py')
            result=wd/(name+'核对.json')
            line=[sys.executable,'-B','-X','utf8',script+'.py','--check',result.name]
            if script=='pack':
                result=wd/'批次来源.json'
                line=line[:5]+['--verify']
                assert line[4]=='pack.py'
            key=f"{len(cost['checks']):02d}"
            desc=dict(folder=directory,cmd=line[1:],before=[sha(src),sha(result)],idx=key)
            start=time.monotonic()
            free=lambda:psutil.virtual_memory().available/2**20
            minimum=free()
            while minimum<2048 and time.monotonic()-start<450:
                time.sleep(3)
                minimum=free()
            if minimum<2048: raise MemoryError(minimum)
            start=time.monotonic()
            with (out/(key+'.log')).open('xb') as fp:
                p=subprocess.Popen(line,cwd=wd,env=env,stdout=fp,stderr=subprocess.STDOUT)
                peak=0
                while p.poll() is None:
                    try:
                        mi=psutil.Process(p.pid).memory_info()
                        peak=max(peak,getattr(mi,'peak_wset',mi.rss)/2**20)
                    except psutil.NoSuchProcess: pass
                    minimum=min(minimum,free())
                    if minimum<1620 or peak>660 or time.monotonic()-start>900:
                        desc['halted']=True
                        p.terminate()
                        p.wait(timeout=20)
                        break
                    time.sleep(.2)
                desc.update(exitcode=p.returncode,elapsed=time.monotonic()-start,
                            min_mib=minimum,peak_mib=peak,after=[sha(src),sha(result)])
            cost['checks'].append(desc)
            cost['end']=now()
            (out/(key+'.json')).write_text(json.dumps(desc,ensure_ascii=False,indent=1),encoding='utf8')
            print(key,directory,script,p.returncode,flush=True)
            if desc.get('halted'):raise RuntimeError(desc)
    (out/'report.json').write_text(json.dumps(cost,ensure_ascii=False,indent=1),encoding='utf8')
    assert all(e['exitcode']==0 and e['before']==e['after'] for e in cost['checks'])
if __name__=='__main__':main()
