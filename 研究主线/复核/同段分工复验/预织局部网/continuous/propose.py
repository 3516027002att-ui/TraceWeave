"""Unlabelled stream proposals. Never read reference, labels or any scored output."""
from pathlib import Path
import os,sys,importlib.util,json,re,time,hashlib,math,ast
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
assert __debug__
B=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fixed_text',B.parent/'methods.py')
t=importlib.util.module_from_spec(spec)
# Text-only path uses standard library to avoid loading any second numerical runtime.
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):
    with p.open('x',encoding='utf8')as f:json.dump(x,f,ensure_ascii=False,allow_nan=False)
def definitions(s):
    return bool(re.search(r'(?:coefficient\s+[α-ω]\d+\s+(?:represents|denotes|captures|measures|indicates|is)\b|[α-ω]\d+\s*\+\s*[α-ω]\d+)',s,re.I))
def reporting(s):
    a=re.search(r'\d|than|smaller|stronger|more|less|differ|compared|lower|higher',s,re.I)
    b=re.search(r'evaluat|effect|confidence',s,re.I)
    return bool(a and b)
def data():
    pack=read(B/'stream.json')
    strings=[pack['text'][i:j]for i,j in pack['spans']]
    return dict(spans=pack['spans'],definition=[i for i,s in enumerate(strings)if definitions(s)],
        target=[i for i,s in enumerate(strings)if reporting(s)],text=strings)
def textual(s):
    word=[t.bag(v,1)for v in s]
    var=[re.findall(r'[α-ω]\d+',v)for v in s]
    role=[t.role(v)for v in s]
    return dict(word=[[t.sim(word[i],q)for q in word[:i]]for i in range(len(s))],
        symbol=[[int(bool(v)and v==b)for b in var[:i]]for i,v in enumerate(var)],
        rule=[[int(v is not None and v==b)for b in role[:i]]for i,v in enumerate(role)])
def validate(path,k):
    g=read(path/(k+'.guard.json'))
    assert g['status']=='ok' and g['seal']==sha(path/'seal.json')
    for name,h in g['files'].items():assert sha(path/name)==h
    return read(path/(k+'.input.json'))
def unit(x):
    z=np.linalg.norm(x,axis=-1,keepdims=True)
    assert (z>0).all()
    return x/z
def tri(m):
    assert np.isfinite(m).all()
    return [a[:j].tolist()for j,a in enumerate(m)]
def angle(x,r):return unit(np.stack([x[a].astype('f8').mean(0) for a in r]))
def inner(q,key,sets):
    # Each query head sees its own key group. Mean over source, target and heads.
    n,h,d=q.shape
    assert h%key.shape[1]==0
    km=np.stack([key[a].mean(0,dtype='f8')for a in sets])
    km=km[:,np.arange(h)//(h//key.shape[1]),:].reshape(len(sets),-1)
    qm=np.stack([q[a].mean(0,dtype='f8')for a in sets]).reshape(len(sets),-1)
    f=q[[a[0]for a in sets]].reshape(len(sets),-1).astype('f8')
    return qm@km.T/(math.sqrt(d)*h),(qm-f)@km.T/(math.sqrt(d)*h)
def density(q,key,sets,bloom):
    # Full denominators, causal rows, no removal of separators. Limit temporary memory.
    n,h,d=q.shape
    factor=h//key.shape[1]
    pos=np.arange(n)
    ag=np.zeros((len(sets),len(sets)))
    sel=np.zeros((n,len(sets)))
    for i,a in enumerate(sets):sel[a,i]=1/len(a)
    for head in range(h):
        kk=key[:,head//factor,:].astype('f8').T
        for start in range(0,n,96):
            cut=slice(start,min(start+96,n))
            z=q[cut,head].astype('f8')@kk/math.sqrt(d)
            if bloom:z+=pos[None,:]*2**(-(head+1)/2)
            z[pos[None,:]>pos[cut,None]]=-np.inf
            z-=z.max(axis=1,keepdims=True)
            np.exp(z,out=z)
            z/=z.sum(axis=1,keepdims=True)
            ag+=(sel[cut].T@z)@sel
    return ag/h
def one(k):
    meta=validate(B,k)
    r,=meta['slots']
    out={}
    with np.load(B/(k+'.states.npz'),allow_pickle=False)as f:
        for l in (4,8,12):
            h=f['h'+str(l)]
            if l in (8,12):
                a=unit(h[[v[-1]for v in r]].astype('f8'))
                out['last'+str(l)]=tri(a@a.T)
            if l==12:
                a=angle(h,r)
                out['mean12']=tri(a@a.T)
            if l==4:
                x=unit(h.astype('f8'))
                out['max4']=[[float((x[a]@x[b].T).max(axis=1).mean())for b in r[:i]]for i,a in enumerate(r)]
                del x
            q,key=f['q'+str(l)],f['k'+str(l)]
            a,b=inner(q,key,r)
            out['raw'+str(l)]=tri(a)
            out['subtract'+str(l)]=tri(b)
            out['density'+str(l)]=tri(density(q,key,r,k=='bloom'))
    assert len(out)==13
    old=validate(B.parent,k)
    cross={}
    with np.load(B.parent/(k+'.states.npz'),allow_pickle=False)as f:
        for l in (4,8,12):
            q,key=f['q'+str(l)],f['k'+str(l)]
            raw=[];sub=[]
            for slots in old['slots']:
                a,b=inner(q,key,slots)
                raw.append(a[-1,:-1].tolist())
                sub.append(b[-1,:-1].tolist())
            cross['raw'+str(l)]=raw
            cross['subtract'+str(l)]=sub
    return dict(stream=out,short=cross)
def measure(name,fn):
    target=B/(name+'.json')
    if mode=='write' and target.exists():raise FileExistsError(name)
    start=time.monotonic()
    res=fn()
    if mode=='write':
        write(target,res)
        write(B/(name+'.lock.json'),dict(utc=time.strftime('%FT%TZ',time.gmtime()),seconds=time.monotonic()-start,
            seal=sha(B/('text.plan.json' if name=='text' else 'seal.json')),score=sha(target),peak=psutil.Process().memory_info().peak_wset/2**20))
    assert res==read(target) and read(B/(name+'.lock.json'))['score']==sha(target)
    print(name,sha(target),time.monotonic()-start,flush=True)
if __name__=='__main__':
    mode,kind=sys.argv[1:]
    assert mode in ['write','check'] and kind in ['text','model','both']
    import psutil
    assert sha(B.parent/'methods.py')==read(B.parent/'seal.json')['pins']['files']['同段分工复验/预织局部网/methods.py']
    for name,h in read(B/'text.plan.json')['files'].items():assert sha(B/name)==h
    if kind in ('text','both'):
        from collections import Counter
        src=ast.parse((B.parent/'methods.py').read_text(encoding='utf8'))
        funcs=[a for a in src.body if isinstance(a,ast.FunctionDef)and a.name in ('role','bag','sim')]
        assert len(funcs)==3
        t.__dict__.update(Counter=Counter,re=re,math=math)
        exec(compile(ast.Module(body=funcs,type_ignores=[]),'fixed_text','exec'),t.__dict__)
        measure('text',lambda:dict(candidates=data(),scores=textual(data()['text'])))
    if kind in ('model','both'):
        if psutil.virtual_memory().available<1100*2**20:raise SystemExit('low RAM')
        for name,h in read(B/'seal.json')['pins']['files'].items():assert sha(B.parent.parent.parent/name)==h
        spec.loader.exec_module(t)
        import numpy as np
        for k in t.KEYS:
            if psutil.virtual_memory().available<1100*2**20:raise SystemExit('low RAM')
            measure(k+'.proposals',lambda:one(k))
