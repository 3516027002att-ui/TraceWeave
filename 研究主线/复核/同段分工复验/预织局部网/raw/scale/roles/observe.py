"""Uniform unlabelled decimal traces (including one decimal place), all earlier sources."""
from pathlib import Path
import sys,re,hashlib,json
import numpy as np
A=Path(__file__).resolve().parent
B=A.parent
sys.path.insert(0,str(B))
K=('qwen','dec','bloom','smol')
argv=sys.argv
sys.argv=['blind.py','x','x']
import blind
sys.argv=argv
blind.pat=re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]+(?!\w|[.][0-9])')
sha,read,put=blind.sha,blind.read,blind.put
def doc(p,d,m):
    s=p.read_bytes().decode()
    assert sha(p)==p.stem
    rec=read(d/'receipt.json')
    assert rec['model']==m and rec['sha']==p.stem
    assert all(sha(d/f)==v for f,v in rec['files'].items())
    o=read(d/'output.json');n=len(o['ids'])
    L=[v for v in blind.spans(s,o['offsets']) if v[2]=='num']
    targets=np.array(sorted({t for _,_,_,c,e,_ in L for t in (c-1,c,e) if t>=0}),int)
    P=np.array([l[3]for l in L]);E=np.array([l[4]+1 for l in L])
    M=np.column_stack([P,E]).reshape((-1,1))
    a={'T':targets,'word':blind.text_baselines(s,L)}
    with np.load(d/'observations.npz',allow_pickle=False)as f:
        for tag in ('12','end'):
            h=f['h'+tag]
            src=np.stack([h[l:r].mean(0,dtype='f8')for l,r in zip(P,E)])
            a['h'+tag]=blind.norm(h[targets].astype('f8'))@blind.norm(src).T
            q=f['q'+tag];k=f['k'+tag]
            if E.max()==n:
                q=np.r_[q,np.zeros_like(q[:1])];k=np.r_[k,np.zeros_like(k[:1])]
            a['a'+tag]=blind.attention(q,k,m=='bloom',targets,M,'f8')/(E-P)[None,:]
    assert all(np.isfinite(z).all()for z in a.values())
    return a,L
def run(write):
    out=A/'reads'
    if write:out.mkdir()
    parent=read(A/'collected.json')
    rows={}
    for m in K:
        assert len(parent['all'][m])==3
        for h,(_,pin)in sorted(parent['all'][m].items()):
            side='roles' if (A/'text'/(h+'.txt')).exists() else 'new'
            p=B/side/'text'/(h+'.txt');d=B/('runs_'+side)/m/h
            assert sha(d/'receipt.json')==pin
            a,L=doc(p,d,m)
            key=m+'-'+h
            path=out/(key+'.npz')
            if write:
                with path.open('xb')as f:np.savez(f,**a)
            with np.load(path,allow_pickle=False)as f:assert set(f.files)==set(a) and all(np.array_equal(z,f[k])for k,z in a.items())
            rows[key]=dict(spans=L,sha=sha(path))
    pin=dict(program=sha(Path(__file__)),parent=sha(A/'collected.json'),method=sha(B/'blind.py'),traces=rows)
    if write:put(out/'record.json',pin)
    assert read(out/'record.json')==pin
    print('blind',sha(out/'record.json'),len(rows),sum(len(v['spans'])for v in rows.values()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
