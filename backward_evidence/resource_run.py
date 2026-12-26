"""Record sampled host load and the process tree memory for one experiment."""
import sys, psutil, json, subprocess, time, os
from pathlib import Path
from datetime import datetime

def load():
    try:
        x=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],
            text=True,capture_output=True,timeout=3,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return dict(zip(['gpu_pct','used_vram_mib','temp_c','gpu_power_w'],map(float,x.stdout.strip().splitlines()[0].split(','))))
    except Exception:return {}

def run(out,args):
    proc=subprocess.Popen([sys.executable,'-B','-u']+args)
    p=psutil.Process(proc.pid)
    rows=[]
    start=time.perf_counter()
    psutil.cpu_percent()
    limit=0
    gpu={}
    while proc.poll() is None:
        now=time.perf_counter()-start
        if now>=limit:
            gpu=load()
            limit=now+2.
        try:
            rss=sum(x.memory_info().rss for x in [p]+p.children(recursive=True) if x.is_running())
        except psutil.Error:
            rss=0
        vm=psutil.virtual_memory()
        rows.append(dict(t=round(now,2),cpu_pct=psutil.cpu_percent(),ram_available_mib=round(vm.available/1048576),
                   rss_mib=round(rss/1048576),**gpu))
        try:proc.wait(timeout=0.4)
        except subprocess.TimeoutExpired:pass
    summary={key:max(r[key] for r in rows if key in r) for key in rows[-1] if key!='ram_available_mib'} if rows else {}
    if rows:summary['min_ram_available_mib']=min(r['ram_available_mib'] for r in rows)
    result={'command':args,'exit':proc.returncode,'finished_local':datetime.now().isoformat(timespec='seconds'),
            'duration_s':round(time.perf_counter()-start,2),'max_sampled':summary,'samples':rows}
    Path(out).write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')
    print(out,summary,flush=True)
    return proc.returncode
if __name__=='__main__':
    raise SystemExit(run(sys.argv[1],sys.argv[2:]))
