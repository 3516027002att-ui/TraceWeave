"""Re-read actual visible symbols, check paths and use exact integer dot products of binary32 differences."""
import os,sys,re,math,hashlib,json
from fractions import Fraction
from itertools import product
from pathlib import Path
from datetime import datetime,timezone
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
B=Path(__file__).resolve().parent
P=B.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def put(p,r):
    def native(x):
        if isinstance(x,np.integer):return int(x)
        raise TypeError(type(x))
    data=json.dumps(r,ensure_ascii=False,allow_nan=False,default=native)
    with p.open('x',encoding='utf8')as f:f.write(data)
out=B/'fixed.json'
lock=B/'fixed.lock.json'
def pin():
    assert sha(B/'contrast.lock.json')=='ec725cb9cc25968926247a9be766b9113ab2bccc971a658b392dd57469b4fc17'
    rec=load(B/'contrast.lock.json')
    for p,h in rec['files'].items():assert sha(P.parent/p)==h
    return [sha(B/'contrast.lock.json'),sha(Path(__file__))]
def rows():
    texts=load(B/'cases.json')['texts']
    grid={}
    for i,t in enumerate(texts):
        matches=re.findall(r'coefficient α([45]) (captures|measures)',t)
        if len(matches)!=2:continue
        assert {a for a,b in matches}==set('45')and {b for a,b in matches}=={'captures','measures'}
        u=int(matches[0][0])-4
        v=int(matches[0][1]=='measures')
        w=int(t[-5])-4 if t.endswith(('α4+α5.','α5+α4.'))else -1
        assert int(dict((p,k)for k,p in matches)['captures'])-4==u^v
        grid[u,v,w]=i
    assert len(grid)==12
    return grid
def exact(x,g):
    # Scale binary32 values by the largest power-of-two denominator.
    pieces={bs:[float(q).as_integer_ratio()for q in x[i]]for bs,i in g.items()}
    scale=max(d for vv in pieces.values()for _,d in vv)
    a={bs:[n*(scale//d)for n,d in vv]for bs,vv in pieces.items()}
    diff=lambda y,z:[t-s for t,s in zip(y,z,strict=True)]
    dot=lambda y,z:sum(t*s for t,s in zip(y,z,strict=True))
    norm=lambda n,div:float(Fraction(n,div*scale**2))
    R={};by=[];cross=[];tr=[];signs=[]
    for w in [-1,0,1]:
        d0,d1=[diff(a[0,v,w],a[1,v,w])for v in [0,1]]
        R[w]=diff(d0,d1)
        delta=dot(d0,d1)
        u=dot(d0,d0)+dot(d1,d1)+2*delta
        r=dot(R[w],R[w])
        assert u-r==4*delta
        by.append([norm(u,16),norm(r,16),norm(-delta,4)])
        signs.append(-delta)
    for i,j in [(-1,0),(-1,1),(0,1)]:
        z=dot(R[i],R[j])
        n=dot(R[i],R[i])*dot(R[j],R[j])
        val=None if not n else math.copysign(math.sqrt(float(Fraction(z*z,n))),z)
        cross.append([norm(z,16),val])
    for w,v in product([0,1],repeat=2):
        c=diff(a[v,v,w],a[1-v,v,w])
        tr.append(norm(dot(R[-1],c),4))
    return [by,cross,tr],dict(scale=scale,signs=signs)
def one(k,grid):
    p=load(B/(k+'.input.json'))
    z=load(B/'scores.json')[k]
    data=load(B/'cases.json')
    pairs=[]
    for v,w in product([0,1],repeat=2):
        i,j=[grid[u,v,w]for u in [0,1]]
        t,s=data['texts'][i],data['texts'][j]
        assert t.split('. ')[1]==s.split('. ')[1] and len(t)==len(s)
        edits=[l for l,(a,b)in enumerate(zip(t,s,strict=True))if a!=b]
        assert len(edits)==2 and all(t[n-1]=='α'for n in edits)
        ia,ib=p['ids'][i],p['ids'][j]
        assert ia[-1]==ib[-1]
        tok=[j for j,(a,b)in enumerate(zip(ia,ib,strict=True))if a!=b]
        pairs.append(dict(v=v,w=w,ix=[i,j],edits=edits,tokens=tok,last24=ia[-24:]==ib[-24:],position=len(ia)-1))
    stats=[];worst=0
    with np.load(B/(k+'.states.npz'),allow_pickle=False)as f:
        for block in ['0','12']:
            mat=f['h'+block].astype('f8')
            tail=mat[[v[-1]for v in p['rows']]]
            ext,proof=exact(tail,grid)
            old={}
            for cut in (0,24):
                raw=np.array([mat[path[-cut:] if i<18 else path].mean(0)for i,path in enumerate(p['paths'])])
                n=np.einsum('ij,ij->i',raw,raw)
                cs=np.einsum('ij,kj->ik',raw[:18],raw[18:])/np.sqrt(np.outer(n[:18],n[18:]))
                worst=max(worst,float(np.max(abs(cs-np.array(z[block][str(cut)]['data'])))))
                r=cs[:,[0,3]].sum(axis=1)-cs[:,[1,2]].sum(axis=1)
                diffs=[[(r[grid[u,v,w]]*(1-2*(u^v)))*1e6 for u in (0,1)]for v,w in product(range(2),repeat=2)]
                old[str(cut)]=dict(follow=sum(min(a)>0 for a in diffs),flip=sum(a*b>0 for a,b in diffs),
                               stable=sum(min(a)>4 for a in diffs),margins=diffs)
            stats.append(dict(values=ext,exact=proof,old=old))
    assert worst<1e-10
    return dict(pairs=pairs,levels=stats,max_error=worst)
def run():
    g=rows()
    return {k:one(k,g)for k in ['qwen','dec','bloom','smol']}
def sealed():
    m=load(lock)
    assert m['inputs']==pin()and m['out']==sha(out)
    return load(out)
def compare(data):
    q=P/'符号分工程序1'
    e=load(q/'output/receipt.json')
    assert sha(q/'cue.py')==e['source'] and sha(q/'run.json')==e['run']
    assert sha(q/'output/cues.json')==e['output']and e['exit']==0 and e['unchanged']and not e['extra']
    assert sha(B/'contrast.json')==e['inputs']['in.json']==load(B/'contrast.lock.json')['packet']
    def flatten(z):
        if type(z)==list:
            for e in z:yield from flatten(e)
        else:yield z
    def eqshape(a,b):
        if type(a)==list:
            assert type(b)==list and len(a)==len(b)
            for x,y in zip(a,b,strict=True):eqshape(x,y)
        else:assert (a is None)==(b is None)
    expected=[[v['values']for v in m['levels']]for m in data.values()]
    got=load(q/'output/cues.json')
    eqshape(expected,got)
    n=0;null=0;worst=0
    for p,r in zip(flatten(expected),flatten(got),strict=True):
        n+=1
        if p is None:null+=1;continue
        assert abs(p-r)<=1.e-9*max(1,abs(p))
        worst=max(worst,abs(p-r))
    print('paired',n,'null',null,'max abs',worst)
def show(d):
    for k,row in d.items():
        e=row['levels'][1];q,c,t=e['values']
        print(k,'positions',[(a['tokens'],a['last24'])for a in row['pairs']],'old',[x['follow']for x in e['old'].values()],row['max_error'])
        print('R/U cos',[(round(math.sqrt(b/a),4)if a else None,round(z,8))for a,b,z in q], [round(x[1],5)if x[1]!=None else None for x in c],
              'transfer',sum(z>0 for z in t),[round(z,7)for z in t])
if __name__=='__main__':
    assert __debug__
    mode,=sys.argv[1:]
    if mode=='run':
        pins=pin()
        assert not out.exists() and not lock.exists()
        put(out,run())
        put(lock,dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins,out=sha(out)))
        print(sha(out))
    elif mode=='show':show(sealed())
    elif mode in ('check','compare'):
        vals=sealed()
        if mode=='check':assert vals==run()
        compare(vals)
    else:raise ValueError(mode)
