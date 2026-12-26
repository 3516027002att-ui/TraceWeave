"""Independent reading of Card & Krueger's public records and frozen metadata. No SAS execution."""
import argparse, hashlib, json, re, zipfile
from pathlib import Path
from collections import Counter
from fractions import Fraction
import numpy as np
ROOT=Path(__file__).resolve().parent

def read(p):
    return json.loads((ROOT/p).read_bytes())

def checksum(p):
    with (ROOT/p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify(*names):
    for k in names:
        for p,dig in read(k+'.json')['files'].items():
            assert dig==checksum(p),p

def run(fn):
    assert __debug__
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--out')
    group.add_argument('--check')
    args=parser.parse_args()
    data=fn()
    if args.out:
        with (ROOT/args.out).open('x',encoding='utf8') as f:
            json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)
    else:
        assert json.loads(json.dumps(data,ensure_ascii=False,allow_nan=False))==read(args.check)
        print('verified',args.check)

def records():
    path='来源/njmin.zip'
    assert checksum(path)=='41a29aec6b489658b20030d044a2b20a5f5a04b871cde41df057afd6013ba587'
    with zipfile.ZipFile(ROOT/path) as z:
        lines=z.read('public.dat').decode('ascii').splitlines()
        book=z.read('codebook').decode('latin1')
        check=z.read('check.sas').decode('latin1').splitlines()
    assert len(lines)==len(set(lines))==410
    fields=[(name,int(a)-1,int(b)) for name,a,b in re.findall(r'^([A-Z][A-Z_0-9]*) +(\d+) +(\d+) +\d+\.\d',book,re.M)]
    assert len(fields)==46
    assert all(line.split()==[line[l:r].strip() for name,l,r in fields] for line in lines)
    cols=np.array([line.split() for line in lines])
    assert cols.shape==(410,46)
    row={name:np.array([float(s) if s!='.' else np.nan for s in value]) for (name,l,r),value in zip(fields,cols.T,strict=True)}
    get=lambda s:row[s]
    s=get('STATUS2').astype(int)
    assert Counter(s)=={0:1,1:399,2:2,3:6,4:1,5:1}
    assert [i+1 for i,v in enumerate(get('SHEET')) if v==407]==[42,168]
    assert len(np.unique(get('SHEET')))==409
    assert (get('STATE')+get('PA1')+get('PA2')==1).all()
    for i,q in [(66,'wage_st>=5.05'),(78,'CLOSED=(STATUS2=3)'),(89,'WAGE_ST>=5.00'),(152,'IF DEMP NE .'),(153,'IF CLOSED=1 OR (CLOSED=0 AND DWAGE NE .)'),(160,'MODEL DEMP=GAP BK KFC ROYS CENTRALJ SOUTHJ PA1 PA2')]:
        assert q in check[i-1],(i,check[i-1])
    def fte(end):
        return sum(get(k+end)*f for k,f in zip(('EMPFT','EMPPT','NMGRS'),(1,.5,1)))
    pre,post=fte(''),fte('2')
    assert (post[s==3]==0).all() and np.isnan(post[np.isin(s,[0,2,4,5])]).all()
    change=post-pre
    active=np.isfinite(change)
    w=get('WAGE_ST')
    strict=active & np.isfinite(w) & np.isfinite(get('WAGE_ST2'))
    actual=active & (strict|(s==3))
    nj=get('STATE').astype(bool)
    w100=w*100
    assert np.allclose(np.round(w100),w100,equal_nan=True)
    g=np.where(nj,np.maximum((5.05-w)/w,0.),0.)
    assert np.isfinite(g[actual]).all()
    return dict(row=row,s=s,pre=pre,post=post,change=change,active=active,strict=strict,actual=actual,
                nj=nj,w=w,w100=np.round(w100),g=g,temporary=np.isin(s,[2,4,5]))

def positions(mask):
    return (np.flatnonzero(mask)+1).tolist()

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=2e-12)
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
