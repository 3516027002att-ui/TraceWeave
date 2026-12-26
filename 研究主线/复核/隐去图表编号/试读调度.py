"""Four dry validations and four first-batch vs single-item comparisons, sequential and guarded."""
import time,subprocess,sys,psutil,json
from pathlib import Path
started=time.monotonic()
low=1e6
events=[]
def sample():
    global low
    x=psutil.virtual_memory().available/2**20
    low=min(x,low)
    return x
for mode in ['dry','sample']:
    for k in ['qwen','dec','bloom','smol']:
        while sample()<2400 and time.monotonic()-started<1500:
            time.sleep(3)
        if sample()<2300:break
        with open(mode+'-'+k+'.log','xb')as f:
            p=subprocess.Popen([sys.executable,'-B','-X','utf8','runner.py',k,'--'+mode],stdout=f,stderr=subprocess.STDOUT)
            while p.poll() is None:sample();time.sleep(.6)
        events.append([mode,k,p.returncode,time.monotonic()-started,sample()])
        if p.returncode:break
    if len(events)!=(4 if mode=='dry' else 8) or events[-1][2]:break
with Path('report.json').open('x',encoding='utf8') as f:json.dump(dict(events=events,low=low),f)
print(len(events),round(low))
if len(events)!=8 or any(e[2]for e in events):raise SystemExit(1)
