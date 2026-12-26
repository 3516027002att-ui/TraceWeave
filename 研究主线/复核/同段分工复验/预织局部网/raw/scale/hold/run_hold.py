"""Adapters for unmodified, calibrated short GPU & CPU proposal workers."""
from pathlib import Path
import sys
A=Path(__file__).resolve().parent;B0=A.parent
sys.path.insert(0,str(B0))
from pool import *
import pool,batch
ROOT=Path('D:/OpenO1-research/20261224/hold')
Q=('qwen','dec')
P=A/'numeric'
def project():
    cf=read(P/'input.json')
    assert cf['program']==sha(A/'addresses.py')and cf['graph']==sha(P/'private.json')and cf['plan']==sha(A/'numeric.md')
    assert cf['source']==sha(A/'source_lock.json')
    return cf
def base():
    ROOT.mkdir(exist_ok=True,parents=True)
    pins={f:sha(B/f)for f in ('calibration.json','operations.md','frozen.json','record.py','pool.py','blind.py','batch.py')}
    q=dict(program=sha(Path(__file__)),method=sha(A/'method.md'),pre=sha(P/'input.json'),pins=pins)
    p=P/'collection.json'
    if not p.exists():put(p,q)
    assert read(p)==q
    for name in pins:
        f=ROOT/name
        if not f.exists():shutil.copyfile(B/name,f)
        assert sha(f)==pins[name]
    assert read(B/'calibration.json')['passes']
def file(h):return P/'text'/(h+'.txt')
def raw(group):
    assert group=='hold'
    return {h:file(h).read_bytes().decode()for h in project()['order']}
def runs(g,m,full=False):
    assert g=='hold' and m in Q
    root=ROOT/'runs_hold'/m;verified={};logs={}
    for done in sorted(root.glob('*.done.json')):
        r=read(done);tag=done.name.split('.')[0];a=read(root/(tag+'.start.json'))
        assert all(r[k]==v for k,v in a.items()if k not in ('low','gpu_min','temp','peak'))
        assert (r['model'],r['group'])==(m,g)and r['pin']==MODELS[m]
        assert r['worker']==sha(B/'record.py')and r['launcher']==sha(B/'pool.py')and r['ops']==sha(B/'operations.md')
        assert r['before']=={**{'text/'+h+'.txt':h for h in r['inputs']},'record.py':r['worker'],'model.json':sha_text(json.dumps(r['pin'],ensure_ascii=False,indent=1))}
        assert r['log']==sha(root/(tag+'.log'))
        if not r['rc']:assert sorted(r['receipts'])==r['inputs']and r['peak']<=2450 and r['low']>=1950 and r['temp']<86 and r['gpu_min']>=1300
        for h,token in r['receipts'].items():
            d=root/h
            assert h not in verified and sha(d/'receipt.json')==token
            t=check_receipt(d,m,h)if full else read(d/'receipt.json')
            assert t['sha']==h==sha(file(h))and t['weight']==MODELS[m]['expected_sha256']and t['model']==m
            verified[h]=t
        logs[tag]=sha(done)
    assert set(verified)==set(project()['order'])
    return verified,logs
def depends():
    assert read(B/'frozen.json')['files']==batch.pins()if batch.B==B else sha(ROOT/'frozen.json')==sha(B/'frozen.json')
def setup():
    base()
    batch.check_locked()
    tempfile.tempdir=str(ROOT)
    pool.B=ROOT;pool.surface=raw
    batch.B=ROOT;batch.check_runs=runs;batch.check_locked=depends
    batch.textfile=lambda g,h:file(h)
def seal(write,full=False):
    out={}
    for m in Q:
        rows=batch.check_reads('hold',m,full)
        p=ROOT/'reads_hold'/m
        out[m]=dict(results=rows,reads={f.name:sha(f)for f in p.glob('*.done.json')},logs=runs('hold',m)[1])
    f=P/'complete.json'
    item=dict(source=sha(P/'collection.json'),models=out)
    if write:put(f,item)
    assert read(f)==item
    print('hold complete',len(rows),sha(f),flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('gpu','cpu','full','check')
    setup()
    if sys.argv[1]=='gpu':
        for m in sys.argv[3:]or Q:
            assert m in Q
            pool.run('hold',m,sys.argv[2])
    elif sys.argv[1]=='cpu':
        for m in sys.argv[3:]or Q:
            assert m in Q
            batch.launch('hold',m,sys.argv[2])
        if len(sys.argv)==3:seal(True)
    else:seal(False,sys.argv[1]=='full')
