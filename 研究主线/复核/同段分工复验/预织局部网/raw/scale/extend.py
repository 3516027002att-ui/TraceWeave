"""Unchanged calibrated GPU launcher. Read only new raw strings for each stream."""
import pool
from pool import *
groups=('base','extra','correct','correct_long','new')
def root(g):
    assert g in groups
    return B if g=='base'else B/g
def ix(g):
    d=root(g);x=read(d/'inventory.json')
    assert sha(d/'researcher.json')==x['graph']and sha(d/'design.md')==x['plan']
    return x
def prev(g):
    seen={}
    for k in groups[:groups.index(g)]:
        for h in ix(k)['order']:seen.setdefault(h,k)
    return {h:seen[h] for h in ix(g)['order'] if h in seen}
def texts(g):
    a=ix(g);d=root(g)
    reuse=prev(g)
    rows={}
    for h in a['order']:
        path=d/'text'/(h+'.txt')
        assert sha(path)==h
        if h in reuse:
            for m in K:check_receipt(B/('runs_'+reuse[h])/m/h,m,h)
            continue
        rows[h]=path.read_bytes().decode('utf8')
    print(g,len(rows),'reused',len(reuse),flush=True)
    return rows
def launch(g,tag):
    assert g in groups[2:]
    d=root(g)
    info=dict(source=sha(B/'extend.py'),inventory=sha(d/'inventory.json'),launcher=sha(B/'pool.py'),reused=prev(g))
    p=d/'reuse.json'
    if not p.exists():put(p,info)
    assert read(p)==info
    pool.surface=texts
    for m in ('qwen','bloom','dec','smol'):pool.run(g,m,tag)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)>=3 and sys.argv[1].isalnum()
    for g in sys.argv[2:]:launch(g,sys.argv[1])
