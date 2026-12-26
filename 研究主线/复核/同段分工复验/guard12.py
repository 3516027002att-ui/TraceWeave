"""Run one offline scorer in its own directory. Terminate only that child on resource failure."""
from pathlib import Path
import subprocess,sys,time,json,datetime,os,psutil
M=2**20
JOBS={'absent':(400,900),'prepare':(480,1500),'grid':(520,1500),'orders':(580,2700),'common':(480,2300)}
JOBS.update(tail=(880,8500),emit=(880,10800),encode=(600,1800),score=(600,1320),distance=(550,1500),evaluate=(570,1800),predict=(550,1500),blind=(500,1500))
def main():
    job,=sys.argv[1:];limit,timeout=JOBS[job]
    target=Path(job+'.py')
    if not target.is_file()or Path('guard.json').exists():raise RuntimeError('input or receipt')
    if psutil.virtual_memory().available<3400*M:raise MemoryError('launch reserve')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
    begin=time.monotonic()
    def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
    record=dict(job=job,start=stamp(),min_mib=1e9,peak_mib=0,samples=0)
    def sample():
        mem=psutil.virtual_memory().available/M
        record['samples']+=1
        if mem<record['min_mib']:record.update(min_mib=mem,min_utc=stamp())
        return mem
    sample()
    with open('stdout.txt','xb')as log,open('error.txt','xb')as err:
        proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(target)]+(['qwen'] if job in ('emit','tail') else []),stdout=log,stderr=err)
        child=psutil.Process(proc.pid)
        while proc.poll() is None:
            avail=sample()
            try:
                m=child.memory_info()
                record['peak_mib']=max(record['peak_mib'],getattr(m,'peak_wset',m.rss)/M)
            except psutil.NoSuchProcess:break
            reason='reserve' if avail<2700 else 'working_set' if record['peak_mib']>limit else 'timeout' if time.monotonic()-begin>timeout else None
            if reason:
                record['reason']=reason
                if proc.poll() is None:proc.terminate()
                break
            time.sleep(.15)
        record.update(exit=proc.wait(),seconds=time.monotonic()-begin,end=stamp())
        sample()
    with open('guard.json','x',encoding='utf8') as f:json.dump(record,f,indent=1)
    print(json.dumps(record))
    sys.exit(int(record['exit']!=0 or 'reason'in record))
if __name__=='__main__':main()
