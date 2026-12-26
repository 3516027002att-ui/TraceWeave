"""Collect only native observations. Upstream graph and metadata are not put in the worker folder."""
from graphs import *
sys.path.insert(0,str(A))
import run_hold as rh, pool, collect_states as cs
import psutil,shutil
ROOT=Path('D:/OpenO1-research/20261224/follow')
def plan(t):
    assert t in ['numeric','joint']
    check_ref()
    src=X/t
    z=read(src/('input.json'if t=='numeric'else 'plan.json'))
    assert z['pre']==sha(X/'pre.json') and z['graph']==sha(src/'private.json')
    assert z['source']==sha(X/'source_lock.json') and not z['files']
    return z
def pins(t):
    return dict(plan=sha(X/t/('input.json'if t=='numeric'else 'plan.json')),adapter=sha(Path(__file__)),pins={p:sha(S/p)for p in ('record.py','pool.py','frozen.json','operations.md','calibration.json','batch.py','blind.py','decisions/collect_states.py','hold/run_hold.py')})
def configure(t):
    q=plan(t);k=X/t/'forward.json'
    assert read(k)['lock']==pins(t)
    if t=='numeric':
        rh.P=X/t;rh.ROOT=ROOT/'tables';rh.project=lambda:plan(t);rh.setup()
    else:
        cs.G=X;cs.ROOT=ROOT/'sentences';cs.plan=plan;cs.setup()
    return q
def job(t,op,tag):
    if op=='lock':
        plan(t);put(X/t/'forward.json',dict(utc=now(),lock=pins(t)));return
    k=configure(t)
    if op=='gpu':
        assert tag and tag.isalnum()
        for m in (K if t=='joint' else rh.Q):
            if pool.free()<3500:raise MemoryError('memory before start')
            if t=='joint':
                pool.run(t,m,tag);cs.verified(t,m)
            else:
                pool.run('hold',m,tag);rh.runs('hold',m)
        if t=='joint':cs.seal(t,True)
    elif op=='cpu':
        assert t=='numeric' and tag and tag.isalnum()
        for m in rh.Q:rh.batch.launch('hold',m,tag)
        rh.seal(True)
    elif op in ('check','full'):
        if t=='joint':cs.seal(t,False,op=='full')
        else:rh.seal(False,op=='full')
    else:raise ValueError()
if __name__=='__main__':
    assert __debug__ and len(sys.argv)in (3,4)
    job(sys.argv[2],sys.argv[1],sys.argv[3]if len(sys.argv)>3 else '')
