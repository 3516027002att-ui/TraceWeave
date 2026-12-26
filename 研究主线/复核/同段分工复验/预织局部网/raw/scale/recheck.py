"""Read-only end-to-end checks. The original receipts and score files are never reissued."""
from pathlib import Path
import json,sys,subprocess,os,hashlib,time,psutil,datetime
B=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
old=['../numeric_check.py check','../contrast.py check','check_gpu.py check','cross_check.py check',
     'batch.py full base extra correct correct_long new','assess.py check base extra correct correct_long new',
     'verify_scores.py check base extra correct correct_long new','origin_verify.py check','origin_score.py check',
     'roles/reference.py check','roles/collect.py check','roles/observe.py check','roles/score_roles.py check',
     'source_audit.py check']
long=[f'long/{key} {k}'for k in ('dev','test')for key in ['build.py check','readout.py full','score.py check']]+[f'long/late_diag.py {k} check'for k in ('dev','test')]
hold=['hold/source.py check','hold/addresses.py check','hold/run_hold.py full','hold/rank_job.py check','hold/test_scores.py check','hold/sensitivity.py check']
new=['decisions/catalog.py check','decisions/table_compare.py check','decisions/subcodes.py check']+[f'decisions/{key} {k}'for k in ('dev','test')for key in ['reference.py check','collect_states.py full','read_job.py check','metrics.py check','frame_job.py check']]
transfer=['decisions/transfer.py rebuild','decisions/transfer.py full','decisions/transfer.py verify']
groups=dict(old=old,long=long,hold=hold,new=new,transfer=transfer)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def launch(keys,tag):
    assert tag.isalnum()
    folder=B/'checks';folder.mkdir(exist_ok=True);target=folder/(tag+'.jsonl')
    env=os.environ.copy()
    env.update({x:'1' for x in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS','NUMEXPR_NUM_THREADS']})
    env.update(PYTHONUTF8='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
    with target.open('x',encoding='utf8')as f:
        for phase in keys:
            for cmd in groups[phase]:
                a=cmd.split();p=B/a[0];assert p.is_file()
                mem=psutil.virtual_memory().available/2**20
                if mem<2850:raise MemoryError(mem)
                start=stamp();t=time.monotonic()
                r=subprocess.Popen([sys.executable,'-B','-X','utf8',str(p),*a[1:]],cwd=p.parent,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                o=psutil.Process(r.pid);peak=0;reason=None
                try:
                    while True:
                        try:data=r.communicate(timeout=.3)[0];break
                        except subprocess.TimeoutExpired:pass
                        mem=min(mem,psutil.virtual_memory().available/2**20)
                        try:peak=max(peak,o.memory_info().peak_wset/2**20)
                        except psutil.NoSuchProcess:pass
                        if mem<1950 or peak>1950 or time.monotonic()-t>2100:
                            reason='resource';r.kill();data=r.communicate()[0];break
                finally:
                    if r.poll()is None:r.kill();r.wait()
                payload=dict(task=cmd,phase=phase,script=sha(p),control=sha(Path(__file__)),start=start,end=stamp(),seconds=time.monotonic()-t,rc=r.returncode,peak=peak,low=mem,stop=reason,stdout=hashlib.sha256(data).hexdigest(),tail=data[-450:].decode('utf8',errors='replace'))
                f.write(json.dumps(payload,ensure_ascii=False)+'\n');f.flush()
                print(cmd,r.returncode,round(payload['seconds']),round(mem),round(peak),flush=True)
                if r.returncode or reason:raise RuntimeError(data[-1000:].decode(errors='replace'))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)>2
    launch(sys.argv[2:],sys.argv[1])
