"""Offline parent. Choose a fresh label on every invocation, e.g. watch.py run1 qwen bloom dec smol."""
from pathlib import Path
import sys, os, subprocess as sp, json, time, hashlib, psutil, datetime as dt

ROOT = Path(__file__).resolve().parent
M = 2**20
FREE_START, FREE_FLOOR, MAX_RSS, TIMEOUT = 3000, 1900, 1450, 300
stamp = lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
free = lambda: psutil.virtual_memory().available/M
digest = lambda x: hashlib.sha256((ROOT/x).read_bytes()).hexdigest()

def supervise(label, model):
    prefix = label+"-"+model
    limit = dict(start_mib=FREE_START, floor_mib=FREE_FLOOR, peak_mib=MAX_RSS, seconds=TIMEOUT)
    first=free()
    rec = dict(utc=stamp(), model=model, limit=limit, first_mib=first, min_mib=first, peak_mib=0, polls=0,
               script_sha256={x:digest(x) for x in ["watch.py","native.py","plan.txt"]})
    receipt=ROOT/(prefix+".monitor.json")
    if receipt.exists(): raise FileExistsError(receipt)
    if first<FREE_START:
        rec["status"]="skipped_start_memory"
    else:
        env=os.environ.copy()
        for name in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS","RAYON_NUM_THREADS","TORCHINDUCTOR_COMPILE_THREADS"]:
            env[name]="1"
        env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                   DO_NOT_TRACK="1",CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false",
                   PYTHONDONTWRITEBYTECODE="1",HF_HUB_DISABLE_PROGRESS_BARS="1")
        cmd=[sys.executable,"-B","-X","utf8","-u","native.py",model,prefix]
        rec["cmd"]=cmd[1:]
        t0=time.monotonic()
        with (ROOT/(prefix+".log")).open("xb") as out:
            p=sp.Popen(cmd,stdout=out,stderr=sp.STDOUT,env=env,cwd=ROOT)
            proc=psutil.Process(p.pid)
            rec["pid"]=p.pid
            try:
                while p.poll() is None:
                    cur=free()
                    rec["min_mib"]=min(rec["min_mib"],cur)
                    try:
                        mi=proc.memory_info()
                    except psutil.NoSuchProcess: break
                    rec["peak_mib"]=max(rec["peak_mib"],mi.rss/M,getattr(mi,"peak_wset",0)/M)
                    rec["polls"]+=1
                    reason=None
                    if cur<FREE_FLOOR: reason="free_below_limit"
                    if rec["peak_mib"]>MAX_RSS: reason="peak_above_limit"
                    if time.monotonic()-t0>=TIMEOUT: reason="timeout"
                    if reason:
                        rec["status"]=reason
                        if p.poll() is None: p.kill()
                        break
                    time.sleep(.025)
            finally:
                if p.poll() is None: p.kill()
                rec["code"]=p.wait()
                rec["seconds"]=time.monotonic()-t0
                rec.setdefault("status","ok" if rec["code"]==0 else "child_error")
        for suffix in [".log",".json"]:
            fname=prefix+suffix
            if (ROOT/fname).is_file(): rec[fname]=digest(fname)
    rec["ended"]=stamp()
    receipt.write_text(json.dumps(rec,indent=2),encoding="utf8")
    print(prefix,rec["status"],round(rec["peak_mib"],2),round(rec["min_mib"],2),rec.get("seconds"),flush=True)
    if rec["status"]!="ok": sys.exit(1)

if __name__=="__main__":
    label,*models=sys.argv[1:]
    assert label.isalnum() and models and set(models)<=set(["qwen","bloom","dec","smol","imports"])
    for model in models: supervise(label,model)

