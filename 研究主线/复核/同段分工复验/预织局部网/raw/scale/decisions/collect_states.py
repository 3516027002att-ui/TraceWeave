"""Run unchanged calibrated GPU worker with text, weights and fixed configuration only."""
from pathlib import Path
import sys
G=Path(__file__).resolve().parent
sys.path.insert(0,str(G.parent))
from pool import *
import pool
ROOT=Path('D:/OpenO1-research/20261224/decisions')
def setup():
    ROOT.mkdir(parents=True,exist_ok=True)
    assert read(B/'calibration.json')['passes']
    for name in ('record.py','pool.py','operations.md','calibration.json'):
        if not(ROOT/name).exists():shutil.copyfile(B/name,ROOT/name)
        assert sha(ROOT/name)==sha(B/name)
    tempfile.tempdir=str(ROOT)
    pool.B=ROOT;pool.surface=texts
def plan(kind):
    assert kind in ['dev','test']
    p=G/kind
    r=read(p/'plan.json')
    assert sha(p/'private.json')==r['graph']
    for f,dg in r['files'].items():assert sha((G if (G/f).is_file()else B)/f)==dg
    return r
def texts(kind):
    return {h:(G/kind/'text'/(h+'.txt')).read_bytes().decode()for h in plan(kind)['order']}
def run_dir(k,m):return ROOT/('runs_'+k)/m
def verified(kind,m,full=False):
    p=run_dir(kind,m)
    logs={};items={}
    for f in sorted(p.glob('*.done.json')):
        k=f.name.split('.')[0];r=read(f);a=read(p/(k+'.start.json'))
        assert all(v==r[s]for s,v in a.items()if s not in ('low','peak','temp','gpu_min'))
        assert (r['group'],r['model'],r['pin'])==(kind,m,MODELS[m])
        assert r['launcher']==sha(B/'pool.py')and r['worker']==sha(B/'record.py')and r['ops']==sha(B/'operations.md')
        assert r['before']=={**{'text/'+h+'.txt':h for h in r['inputs']},'record.py':r['worker'],'model.json':sha_text(json.dumps(MODELS[m],ensure_ascii=False,indent=1))}
        assert r['log']==sha(p/(k+'.log'))
        assert set(r['receipts'])<=set(r['inputs'])<=set(plan(kind)['order'])
        if not r['rc']:assert r['low']>=1950 and r['peak']<=2450 and r['temp']<86 and r['gpu_min']>=1300 and not r.get('stopped')and sorted(r['receipts'])==r['inputs']
        for h,z in r['receipts'].items():
            assert h not in items and z==sha(p/h/'receipt.json')and sha(G/kind/'text'/(h+'.txt'))==h
            rep=check_receipt(p/h,m,h)if full else read(p/h/'receipt.json')
            assert rep['sha']==h and rep['model']==m and rep['weight']==MODELS[m]['expected_sha256']
            items[h]=rep
        logs[f.name]=sha(f)
    assert sorted(items)==plan(kind)['order']
    assert sum(r['size']for r in items.values())==plan(kind)['tokens'][m]
    return items,logs
def seal(kind,write,full=False):
    x={}
    for m in K:
        records,logs=verified(kind,m,full)
        x[m]=dict(logs=logs,files={h:r['files']for h,r in records.items()})
    f=G/kind/'states.json'
    info=dict(plan=sha(G/kind/'plan.json'),adapter=sha(Path(__file__)),models=x,pins={n:sha(B/n)for n in ('pool.py','record.py','operations.md','calibration.json')})
    if write:put(f,info)
    assert read(f)==info
    print(kind,sha(f),len(records),sum(plan(kind)['tokens'].values()),flush=True)
    return x
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('run','full','check')
    setup()
    kind=sys.argv[2];p=G/kind/'states.json'
    if sys.argv[1]=='run':
        assert not p.exists()
        if kind=='test':assert (G/'freeze.json').is_file()
        for m in K:
            pool.run(kind,m,sys.argv[3]);verified(kind,m)
    seal(kind,sys.argv[1]=='run',sys.argv[1]=='full')
