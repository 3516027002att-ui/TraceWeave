"""A single invocation with a fixed group of readers. No retry and no alteration of outputs."""
import sys, time, subprocess, json, psutil
from pathlib import Path
start=time.monotonic()
models=sys.argv[1:]
assert models and len(set(models))==len(models) and set(models)<=set(('qwen','dec','bloom','smol'))
events=[]
low=1e6
def available():
    global low
    x=psutil.virtual_memory().available/2**20
    low=min(low,x)
    return x
for model in models:
    wait_start=time.monotonic()
    while available()<3000 and time.monotonic()-wait_start<2500:time.sleep(4)
    if available()<2850:break
    t0=time.monotonic()
    with Path(model+'.log').open('xb')as f:
        proc=subprocess.Popen([sys.executable,'-B','-X','utf8','pool.py',model],stdout=f,stderr=subprocess.STDOUT)
        while proc.poll() is None:available();time.sleep(1)
    events.append(dict(key=model,exit=proc.returncode,free=available(),start=t0-start,seconds=time.monotonic()-t0))
    if proc.returncode:break
with open('report.json','x',encoding='utf8') as f:json.dump(dict(events=events,low=low,models=models),f)
print(len(events),round(low))
if len(events)!=len(models) or any(e['exit'] for e in events):raise SystemExit(1)
