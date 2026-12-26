"""Reproduce counts serially by stage to limit RAM. No new candidate pool."""
import sys,tempfile,json,hashlib,subprocess,os,time,platform,psutil,argparse
from pathlib import Path
from importlib.metadata import version
from openhop_source import DIGEST,verified

BASE=Path(__file__).resolve().parent
OUT=BASE/'reusepool_results.json'
FILES=['openhop_source.py','openhop_light.py','openhop_rank.py','openhop_wire.py','openhop_design.json',
       'openhop_audit.json','openhop_skim.txt','seam_core.py','evidence_units.py','probe.py',
       'reusepool_run.py','reusepool_check.py','reusepool_extract.py','reusepool_measure.py','reusepool_group.py']

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def protocol():
    return dict(source=DIGEST,scope='Exploratory exact reuse. Original HotpotQA audit candidates. Grouping only uses questions. No gold or answer column read. Single-worker processing.',
        script_sha={x:sha(BASE/x) for x in FILES},
        packages={p:version(p) for p in ('tokenizers','numpy','pyarrow','lightgbm')},
        python=platform.python_version(),tokenizer=json.loads((BASE/'openhop_lock.json').read_bytes())['tokenizer'],
        stages=['rank','tokens','measure','independent'],shuffles=24,shuffle_seed=228391,
        note='Reported within means repeated weight inside each question. Cross means additional weight beyond per-question deduplication, with batches independent. Global all = one batch. ceiling.64 = nonoverlapping original-order windows. paired added after first inspection. No cost or speed extrapolation from ID counts.')

def run(cmd,folder):
    limit=time.monotonic()+180.
    while psutil.virtual_memory().available<1536*2**20:
        if time.monotonic()>=limit:raise RuntimeError('Retry when available memory is above 1536 MiB')
        print('Deferring next stage until free RAM exceeds 1536 MiB',flush=True)
        time.sleep(5)
    t=time.perf_counter()
    samples=[]
    # Restrict the child process; a previous run may share the host with other work.
    proc=subprocess.Popen([sys.executable,'-B','-u',*cmd,str(folder)],cwd=BASE,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    child=psutil.Process(proc.pid)
    if hasattr(child,'cpu_affinity'):
        try:child.cpu_affinity([child.cpu_affinity()[-2]])
        except (psutil.Error,IndexError):pass
    while proc.poll() is None:
        try:
            info=child.memory_info()
            mem=getattr(info,'peak_wset',info.rss)/2**20
            samples.append((mem,psutil.virtual_memory().available/2**20))
            if mem>398:
                proc.terminate()
                proc.wait()
                raise RuntimeError('memory guard')
        except psutil.NoSuchProcess:pass
        try:proc.wait(timeout=.18)
        except subprocess.TimeoutExpired:pass
    if proc.returncode:raise RuntimeError((cmd,proc.returncode))
    return dict(peak_mib=round(max(x for x,y in samples),3),min_available_mib=round(min(y for x,y in samples),3),
                elapsed_s=round(time.perf_counter()-t,4))

def deterministic(d):
    snapshot=json.loads(json.dumps(d))
    snapshot.pop('resources')
    for name in ('rank','tokens','measure','independent'):snapshot[name].pop('peak_mib')
    for state in snapshot['measure']['operations'].values():
        state.pop('median_ms')
        state.pop('samples_ms')
    return snapshot

def main():
    assert __debug__ and verified()
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true',help='Write a fresh record after validation')
    args=p.parse_args()
    obj=dict(protocol=protocol(),resources={})
    with tempfile.TemporaryDirectory(prefix='reusepool-') as temp:
        folder=Path(temp)
        for stage,cmd in [('rank',['reusepool_extract.py','rank']),('tokens',['reusepool_extract.py','tokens']),
                          ('measure',['reusepool_measure.py']),('independent',['reusepool_check.py','--independent'])]:
            obj['resources'][stage]=run(cmd,folder)
            obj[stage]=json.loads((folder/('reusepool_'+stage+'.json')).read_bytes())
            print('completed',stage,obj['resources'][stage],flush=True)
    if args.save:OUT.write_text(json.dumps(obj,indent=1)+'\n',encoding='utf8')
    else:assert deterministic(obj)==deterministic(json.loads(OUT.read_bytes()))
    print('PASS original requests, exact counts and packet replayed')
if __name__=='__main__':main()
