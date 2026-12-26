"""Replay just the pre-registered score contrasts on the earlier shared cache via row groups.
No weight loads. Directly verify against normalized log attention differences."""
from pathlib import Path
import sys,os,time
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import psutil
p=psutil.Process()
p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
def room():
    m=psutil.virtual_memory().available/2**20
    if m<350 or p.memory_info().peak_wset>155*2**20:raise SystemExit('memory guard')
    return m
start=room()
import numpy as np
from propose import B,sha,read,validate,write
sys.path.insert(0,str(B.parent))
from judge import metrics,labels
def calculate(k):
    old=validate(B.parent,k)
    out={}
    seek=0
    worst=0
    minimum=room()
    for layer in (4,8,12):
        with np.load(B.parent/(k+'.states.npz'),allow_pickle=False)as f:
            q=f['q'+str(layer)]
            key=f['k'+str(layer)]
        h,dim=q.shape[1:]
        raw=[];center=[]
        for path,slots in zip(old['paths'],old['slots'],strict=True):
            minimum=min(minimum,room())
            passage=slots[-1]
            candidates=slots[:-1]
            positions={j:i for i,j in enumerate(path)}
            i0=positions[passage[0]]
            selector=np.zeros((len(path),len(candidates)))
            for n,indices in enumerate(candidates):
                offsets=[positions[j]for j in indices]
                assert max(offsets)<i0
                selector[offsets,n]=1/len(offsets)
            x=np.arange(len(path))
            mass=np.zeros(len(candidates));res=np.zeros_like(mass)
            direct=np.zeros_like(mass)
            mask=x[None,:]>np.array([positions[v]for v in passage])[:,None]
            for u in range(h):
                v=u//(h//key.shape[1])
                logits=q[passage,u].astype('f8')@key[path,v].astype('f8').T/np.sqrt(dim)
                mass+=logits.mean(0)@selector/h
                res+=(logits.mean(0)-logits[0])@selector/h
                if k=='bloom':logits+=x*2**(-(u+1)/2)
                logits[mask]=-np.inf
                logits-=logits.max(axis=1,keepdims=True)
                logp=logits[:,:i0]-np.log(np.exp(logits).sum(axis=1,keepdims=True))
                direct+=(logp.mean(0)-logp[0])@selector[:i0]/h
            gap=(direct-direct[:1])-(res-res[:1])
            worst=max(worst,float(abs(gap).max()))
            seek+=len(gap)-1
            raw.append(mass.tolist());center.append(res.tolist())
        del q,key
        out['raw'+str(layer)]=raw
        out['subtract'+str(layer)]=center
    assert worst<1e-10
    return dict(equations=seek,worst=worst,scores=out),minimum
def main(mode):
    assert __debug__ and mode in ('write','check')
    plan=read(B/'text.plan.json')
    for name,digest in plan['files'].items():assert sha(B/name)==digest
    minimum=start
    data={}
    for k in ('qwen','dec','bloom','smol'):
        data[k],m=calculate(k)
        minimum=min(m,minimum)
    dest=B/'short.json'
    if mode=='write':
        write(dest,data)
        write(B/'short.lock.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),sha=sha(dest),code=sha(Path(__file__)),
            plan=sha(B/'text.plan.json'),minimum=minimum,peak=p.memory_info().peak_wset/2**20))
    assert read(dest)==data and read(B/'short.lock.json')['sha']==sha(dest)
    results={}
    for k,result in data.items():
        results[k]={}
        for name,z in result['scores'].items():
            t=metrics(labels(),z,1e-8)
            print(k,name,*[t['stats'][g]['both']for g in 'RMF'],[x for x,a in t['cases'].items()if x[0]=='R'and a['got']==[a['target']]*2])
            results[k][name]=t
    dst=B/'short.checked.json'
    if mode=='write':write(dst,results)
    assert read(dst)==results
    print(minimum,p.memory_info().peak_wset/2**20,max(r['worst']for r in data.values()))
if __name__=='__main__':main(sys.argv[1])
