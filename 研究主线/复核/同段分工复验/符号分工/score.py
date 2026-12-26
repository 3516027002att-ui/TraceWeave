"""Post-run replay of precommitted contrasts from the saved representations."""
from pathlib import Path
from collections import defaultdict,Counter
import re,hashlib,os,json,sys,math
from itertools import product
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import build
B=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inventory(xs,labels):
    a=defaultdict(Counter)
    for x,y in zip(xs,labels,strict=True):a[x][y]+=1
    return [len(a),sum(max(q.values())for q in a.values()),sum(len(q)>1 for q in a.values())]
def symbol(s):
    a=re.search(r'coefficient α([45]) captures the effect',s)
    b=re.search(r'coefficient α([45]) measures the differential',s)
    if not a or not b:return None
    assert a[1]!=b[1]
    return int(a[1])-4
def count_rules(v,ids):
    res={}
    for task in 'DSAXE':
        subset=[(x,i)for k,x,y,z,i in v['design']if k==task]
        labels,ii=zip(*subset)
        ss=[v['texts'][i]for i in ii]
        words=[tuple(re.findall('α[45]',s))for s in ss]
        obs=dict(visible=ss,ordered=words,bag=[tuple(sorted(q))for q in words],native=[tuple(ids[i])for i in ii],
                 native_bag=[tuple(sorted(ids[i]))for i in ii],end=[tuple(ids[i][-24:])for i in ii])
        assert all(symbol(s)==(x if task in 'DS'else None)for s,x in zip(ss,labels))
        res[task]={k:inventory(vals,labels)for k,vals in obs.items()}
    return res
def analyze(v,cs,mat,ids):
    result={}
    for task in 'DSAXE':
        gs={};metrics=Counter()
        for action,x,y,z,i in v['design']:
            if action!=task:continue
            s=cs[i]*1e6
            u=float(s[0]-s[1]);w=float(s[2]-s[3])
            q=1-2*x
            gs[x,y,z]=[u,w,u-w,i]
            metrics.update(n=1,first=int(q*u>0),other=int(-q*w>0),both=int(min(q*u,-q*w)>0),stable=int(min(q*u,-q*w)>2),
                           pair=int(q*(u-w)>0),pair_safe=int(q*(u-w)>4),tie=int(u==w),same=int(u*w>0))
        changes={}
        for n,name in enumerate('xyz'):
            entries=[]
            for bits,(u,w,a,i)in gs.items():
                if bits[n]:continue
                opp=list(bits);opp[n]=1
                if tuple(opp)not in gs:continue
                c,d,b,j=gs[tuple(opp)]
                va,vb=mat[i],mat[j]
                gap=1-float(va@vb/(np.linalg.norm(va)*np.linalg.norm(vb)))
                entries.append([i,j,gap,bool(a*b<0),bool(n==0 and a>0 and b<0),bool(n==0 and a>4 and b< -4),ids[i][-1]==ids[j][-1]])
            if entries:
                changes[name]=dict(count=len(entries),flip=sum(t[3]for t in entries),follow=sum(t[4]for t in entries),
                                   follow_safe=sum(t[5]for t in entries),token_equal=sum(t[6]for t in entries),
                                   distance=math.fsum(t[2]for t in entries)/len(entries),values=entries)
        result[task]=dict(stats=dict(metrics),edges=changes,scores={''.join(map(str,key)):z for key,z in gs.items()})
    return result
def one(k,case):
    from tokenizers import Tokenizer
    seal=read(B/'seal.json')
    for f,h in seal['pins']['files'].items():assert sha(B.parent.parent/f)==h
    assert sha(B.parent/'指代四模型/engine.py')==seal['pins']['implementation']
    meta=seal['pins']['models'][k]
    base=Path.home()/'.cache/huggingface/hub'if k=='dec'else Path('D:/model/OpenO1')
    tok=base/meta['snapshot']/'tokenizer.json'
    assert sha(tok)==meta['tokenizer']
    enc=Tokenizer.from_file(str(tok));enc.no_truncation();enc.no_padding()
    name=lambda ext:B/(k+'.'+ext)
    rec=read(name('guard.json'))
    assert rec['status']=='ok'and rec['exit']==0 and rec['seal']==sha(B/'seal.json')
    for f,h in rec['files'].items():assert sha(B/f)==h
    native=read(name('input.json'));s=read(name('json'))
    assert s['weight_sha256']==meta['expected_sha256']and s['state_sha256']==sha(name('states.npz'))
    texts=case['texts']+case['queries']
    samples=[enc.encode(t,add_special_tokens=False)for t in texts]
    ids=[q.ids for q in samples]
    offs=[[list(v)for v in q.offsets]for q in samples]
    assert ids==native['ids']and offs==native['offsets']
    spans=[]
    for i,t in enumerate(texts):
        for m in re.finditer('α[45]',t):
            overlap=[j for j,(a,b)in enumerate(offs[i])if a<m.end()and b>m.start()]
            assert overlap
            spans.append([i,m.start(),m.end(),m.group(),overlap])
    result=dict(rules=count_rules(case,ids),spans=spans)
    with np.load(name('states.npz'),allow_pickle=False)as f:
        addr={():-1};back={-1:()}
        for i,(tok,prev,pos)in enumerate(zip(f['ids'],f['parent'],f['pos'],strict=True)):
            p=back[int(prev)]
            assert len(p)==pos
            t=p+(int(tok),)
            assert t not in addr
            addr[t]=i;back[i]=t
        paths=[[addr[tuple(row[:j+1])]for j in range(len(row))]for row in ids]
        assert paths==native['paths']
        for level in ['0','12']:
            mat=f['h'+level].astype('f8')
            assert np.isfinite(mat).all()
            last=mat[[p[-1]for p in paths[:18]]]
            z={}
            for cutoff in [24,0]:
                src=np.stack([mat[p[-cutoff:] if i<18 else p].sum(0)for i,p in enumerate(paths)])
                q=src/np.linalg.norm(src,axis=1,keepdims=True)
                cs=q[:18]@q[18:].T
                assert cs.shape==(18,4)
                if cutoff:assert np.max(np.abs(cs-np.array(s['layers'][level])))<1e-10
                z[str(cutoff)]=dict(data=cs.tolist(),analysis=analyze(case,cs,last,ids))
            result[level]=z
    return result
def show(d):
    for k,res in d.items():
        print(k,'native bag',res['rules']['S']['native_bag'],'overlap',dict(Counter(len(z[-1])for z in res['spans'])))
        for layer,window in product(['0','12'],['24','0']):
            a=res[layer][window]['analysis']
            for name in 'DS':
                z=a[name]
                r=z['stats'];print(k,layer,window,name,*[r[s]for s in 'n first other both stable pair pair_safe same'.split()],
                   'flip/follow/cos_gap',*[n+':'+str(q['flip'])+'/'+str(q['follow'])+'/'+format(q['distance'],'.6g')for n,q in z['edges'].items()])
if __name__=='__main__':
    mode,=sys.argv[1:]
    assert __debug__
    path=B/'scores.json'
    if mode in ('run','check'):
        d=build.build()
        assert d==read(B/'cases.json')
        obj={k:one(k,d)for k in ('qwen','dec','bloom','smol')}
        if mode=='run':
            with path.open('x',encoding='utf8')as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        assert obj==read(path)
        print(sha(path))
    elif mode=='show':show(read(path))
    else:raise ValueError(mode)
