"""Run existing archive checks without writing to the archives or loading any weights."""
from pathlib import Path
import os, sys, time, json, hashlib, subprocess, platform
from datetime import datetime, timezone
import psutil
SUITE={
    "快餐店的两种对照":[('check_tables','表格'),('check_ranges','范围'),('check_members','门店')],
    "两条工资线":[('check_text','输入'),('../check_choice_arrays','向量'),('check_answers','判读')],
    "哪版在用":[('check_inputs','输入'),('check_vectors','向量'),('check_readout','判读')],
    "动作与名称":[('check_inputs_action','输入'),('check_actvectors','向量'),('check_actscore','判读'),('check_combine','合算')],
    "决定后来改了":[('check_text','输入'),('../check_choice_arrays','向量'),('check_answers','判读')],
    "断点两边":[('rd_common','文字'),('check_tables','表格'),('check_count','人数'),('check_influence','作用'),('check_dual','合用'),('check_roots','同根')],
    "研究对象和样本":[('check_text','输入'),('../check_choice_arrays','向量'),('check_answers','判读')],
}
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
            key=f"{len(cost['checks']):02d}"
            desc=dict(folder=directory,cmd=line[1:],before=[sha(src),sha(result)],idx=key)
            start=time.monotonic()
            free=lambda:psutil.virtual_memory().available/2**20
            minimum=free()
            if minimum<2100: raise MemoryError(minimum)
            with (out/(key+'.log')).open('xb') as fp:
                p=subprocess.Popen(line,cwd=wd,env=env,stdout=fp,stderr=subprocess.STDOUT)
                peak=0
                while p.poll() is None:
                    try:
                        mi=psutil.Process(p.pid).memory_info()
                        peak=max(peak,getattr(mi,'peak_wset',mi.rss)/2**20)
                    except psutil.NoSuchProcess: pass
                    minimum=min(minimum,free())
                    if minimum<1350 or peak>1150 or time.monotonic()-start>900:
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
