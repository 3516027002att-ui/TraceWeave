"""Single new raw window. Other two readings are content-addressed copies from new."""
from pathlib import Path
import sys
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent))
import pool
from pool import *
def raw(g):
    assert g=='roles'
    spec=read(A/'inventory.json')
    assert spec['plan']==sha(A/'design.md') and spec['graph']==sha(A/'reference.json')
    assert spec['code']==sha(A/'reference.py')
    return {h:(A/'text'/(h+'.txt')).read_bytes().decode()for h in spec['order']}
def saved(m,h):
    return B/('runs_roles'if (A/'text'/(h+'.txt')).exists()else 'runs_new')/m/h
def verify(write):
    old=read(B/'new/inventory.json')
    assert all(h not in old['order'] for h in raw('roles'))
    keys=sorted(v['hash']for v in read(A/'reference.json').values())
    assert len(set(keys))==3 and set(keys)-set(old['order'])==set(raw('roles'))
    result={}
    for m in K:
        result[m]={}
        for h in keys:
            f=saved(m,h)
            log=next(x for x in sorted(f.parent.glob('*.done.json')) if h in read(x)['receipts'])
            a=read(log)
            assert a['launcher']==sha(B/'pool.py') and a['worker']==sha(B/'record.py')
            assert a['pin']==MODELS[m] and a['rc']==0 and a['log']==sha(f.parent/(log.name.split('.')[0]+'.log'))
            assert a['before']=={**{'text/'+k+'.txt':k for k in a['inputs']},'record.py':a['worker'],'model.json':sha_text(json.dumps(a['pin'],allow_nan=False,ensure_ascii=False,indent=1))}
            assert a['receipts'][h]==sha(f/'receipt.json')
            assert sha((A if h in raw('roles')else B/'new')/'text'/(h+'.txt'))==h
            check_receipt(f,m,h)
            result[m][h]=[sha(log),sha(f/'receipt.json')]
    pin=dict(source=sha(Path(__file__)),manifest=sha(A/'inventory.json'),all=result)
    dst=A/'collected.json'
    if write:put(dst,pin)
    assert read(dst)==pin
    print('verified',sha(dst))
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('run','check')
    if sys.argv[1]=='run':
        assert len(sys.argv)==3
        pool.surface=raw
        for m in K:pool.run('roles',m,sys.argv[2])
    verify(sys.argv[1]=='run')
