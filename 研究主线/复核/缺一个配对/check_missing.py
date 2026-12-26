"""Score the pre-registered contrast by parsing each prompted legend independently."""
import hashlib,re,math,json,sys,os,argparse
from itertools import permutations,product
from collections import Counter,defaultdict
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
from tokenizers import Tokenizer
import numpy as np
from make import HERE,build
sys.path.insert(0,str(HERE.parent))
from four_readers import HASH,FOLDERS
COLS=('red','green','yellow')
PAN=('a','b','c')
ORDERS=list(permutations(range(3)))
EPS=1e-4


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def parse(row):
    s=row["body"]
    parts=s.split('In panel (')
    assert len(parts)==4 and 'fictional' in parts[0]
    m=np.zeros((3,3),dtype=np.int8)
    order=[]; turns=[];form=[]
    for piece in parts[1:]:
        p,phrase=piece.strip().split('), ')
        i=PAN.index(p); order.append(i)
        colors=[COLS.index(u) for u in re.findall('red|green|yellow',phrase)]
        dirs=[1 if x=='increase' else -1 for x in re.findall('increase|decrease',phrase)]
        assert len(set(colors))==len(colors)==2 and sorted(dirs)==[-1,1]
        turns.append(int(colors[0]>colors[1]))
        if phrase.endswith('respectively.'):
            form.append(1)
            assert ' and '.join(COLS[k] for k in colors)+' indicate ' in phrase
        else:
            form.append(0)
            pairs=re.findall(r'(red|green|yellow) indicates an? (increase|decrease)',phrase)
            assert len(pairs)==2
        m[i,colors]=dirs
    assert len(set(turns))==len(set(form))==1
    yes=m!=0
    assert np.all(yes.sum(axis=0)==2) and np.all(yes.sum(axis=1)==2)
    needed=[tuple(map(int,np.argwhere(~yes[i]).flatten())) for i in range(3)]
    miss=tuple(x for x, in needed)
    flip=int(m[0,np.where(yes[0])[0][0]]<0)
    assert [m[i,np.where(yes[i])[0][0]] for i in range(3)]==[(-1)**(flip+i) for i in range(3)]
    for j,msg in enumerate(row['prompts']):
        assert msg.startswith(s+'\n')
        [a]=re.findall(r'panel \((.)\)',msg[len(s):])
        [b]=re.findall(r'\b(red|green|yellow)\b',msg[len(s):])
        assert (a,b)==(PAN[j//6],COLS[j//2%3])
        assert ('Yes or No' in msg)==(j%2==0)
    return (form[0],turns[0],flip,ORDERS.index(tuple(order)),ORDERS.index(miss)),m


def reference():
    for path,f in read(HERE/'运行前.json')['files'].items():assert sha(HERE/path)==f
    assert build()==(HERE/'inputs.json').read_bytes()
    rows=read(HERE/'inputs.json')
    keys,truth=zip(*(parse(r) for r in rows))
    assert list(keys)==list(product(range(2),range(2),range(2),range(6),range(6)))
    assert len(rows)==len({s for r in rows for s in r['prompts']})//18==288
    return rows,np.asarray(keys),np.stack(truth)


def center(v):
    z=v.astype(float)
    return z-z.mean(axis=1,keepdims=True)-z.mean(axis=2,keepdims=True)+z.mean(axis=(1,2),keepdims=True)


def read_held(h,keys,y):
    z=center(h); truth=y!=0
    assert np.max(abs(z.sum(axis=1)))<1e-8 and np.max(abs(z.sum(axis=2)))<1e-8
    out=np.zeros(y.shape)
    # Each training item contributes equal numbers of positives (6) and negatives (3) across records.
    contrast=np.einsum('bijk,bij->bk',z,np.where(truth,1/6,-1/3))
    folds=[]
    for style,o,p in product(range(2),range(6),range(6)):
        a=(keys[:,0]!=style)&(keys[:,3]!=o)&(keys[:,4]!=p)
        b=(keys[:,0]==style)&(keys[:,3]==o)&(keys[:,4]==p)
        assert a.sum()==100 and b.sum()==4 and not (a&b).any()
        u=contrast[a].mean(axis=0)
        norm=float(u@u)
        folds.append(norm)
        if norm<=1e-12:continue
        # Cross-check projection by the two training centroids and squared-distance differences.
        plus=z[a][truth[a]].mean(axis=0)
        minus=z[a][~truth[a]].mean(axis=0)
        np.testing.assert_allclose(plus-minus,u,atol=1e-10,rtol=1e-9)
        out[b]=(z[b]@u)/norm
        check=((z[b]-minus)**2-(z[b]-plus)**2).sum(axis=-1)/(2*norm)
        check+=float(plus@plus-minus@minus)/(2*norm)
        np.testing.assert_allclose(out[b],check,rtol=1e-6,atol=1e-6)
    return out,folds


def aggregate(h,k):
    groups=h.reshape(2,2,2,6,6)
    return dict(form=groups.sum((1,2,3,4)).tolist(),both=int(groups.all(axis=0).sum()),
                all4=int(groups.all(axis=(0,1)).sum()),all6=int(groups.all(axis=4).sum()),
                both6=int(groups.all(axis=(0,4)).sum()),all4x6=int(groups.all(axis=(0,1,4)).sum()))


def assess(v,k,truth):
    assert np.isfinite(v).all() and v.shape==truth.shape
    y=truth!=0
    direct=np.where(y,v,-v)>EPS
    row_mask=np.where(y,v,np.inf)
    absent=np.where(y,0.,v)
    r=(row_mask.min(axis=2)-absent.sum(axis=2))
    c=(row_mask.min(axis=1)-absent.sum(axis=1))
    worst=np.minimum(r.min(axis=1),c.min(axis=1))
    ids=k[:,4]
    costs=np.stack([v[:,range(3),p].sum(axis=1) for p in ORDERS],axis=1)
    true=costs[np.arange(len(v)),ids]
    np.testing.assert_allclose(true,absent.sum(axis=(1,2)),atol=1e-10)
    costs[np.arange(len(v)),ids]=np.inf
    gap=costs.min(axis=1)-true
    assert not np.any((worst>EPS)&(gap<=EPS))
    return dict(primary=aggregate(worst>EPS,k),match=aggregate(gap>EPS,k),
                positive=int(direct[y].sum()),negative=int(direct[~y].sum()),
                all9=aggregate(direct.all(axis=(1,2)),k),
                comparisons=int((r>EPS).sum()+(c>EPS).sum()),
                tie=int((np.abs(v)<=EPS).sum()),local=worst.tolist(),margins=gap.tolist(),values=v.tolist())


def evaluate(key,rows,keys,truth,tokens):
    path=(Path.home()/'.cache/huggingface/hub' if key=='dec' else Path('D:/model/OpenO1'))/FOLDERS[key]
    if tokens:tk=Tokenizer.from_file(str(path/'tokenizer.json'))
    layers=[0,1,16,32] if key=='smol' else [0,1,12,24]
    info=[];values=[];vectors=defaultdict(list)
    core=sha(HERE.parent/'four_readers.py'); script=sha(HERE/'runner.py'); inp=sha(HERE/'inputs.json')
    for g in range(48):
        p=HERE/'执行'/key/f'{g:02}'
        stream=read(p.with_suffix('.json'));m=stream['meta'];ans=stream['answers']
        for name,x in dict(g=f'{g:02}',key=key,layers=layers,script=script,weight=HASH[key],
                           revision=FOLDERS[key],arrays=sha(p.with_suffix('.npz')),core=core,input=inp).items():
            assert m[name]==x,name
        assert len(ans)==108 and m['shape'][0]==114 and len(set(m['obs']))==114
        assert 0<m['peak']<=550*2**20 and m['available']>=800 and m['count']<=1800
        info.append({k:m[k] for k in ['seconds','peak','available','count','raw','weight_bytes']})
        if tokens:
            assert sha(path/'tokenizer.json')==m['tokenizer'] and sha(path/'config.json')==m['config']
        visits=[];prefixes={};outnodes=set();lengths=[]
        for a,row in enumerate(rows[g*6:g*6+6]):
            assert row['id']==f'{g:02}{a}'
            for b,x in enumerate([row['body']]+row['prompts']):
                if tokens:
                    ids=tk.encode(x,add_special_tokens=False).ids
                    assert tk.decode(ids,skip_special_tokens=False)==x
                    w=a*19+b
                    assert m['output_ids'][w]==ids[-1] and m['output_pos'][w]+1==len(ids)
                    start=-1
                    for token in ids:start=prefixes.setdefault((start,token),len(prefixes))
                    visits.append(start)
                if b==0:continue
                rec=ans[a*18+b-1]
                assert rec['col']==b-1 and rec['row']==row['id']
                lengths.append(rec['length'])
                target=[' No',' Yes'] if b%2 else [' decrease',' increase']
                for name,units,lp in zip(target,rec['ids'],rec['logp'],strict=True):
                    assert len(units)==len(lp)>0 and all(z<=0 and math.isfinite(z) for z in lp)
                    if tokens:
                        assert len(ids)==rec['length'] and tk.encode(x+name,add_special_tokens=False).ids==ids+units
                        root=start
                        for t in units[:-1]:
                            outnodes.add(root)
                            root=prefixes.setdefault((root,t),len(prefixes))
                        outnodes.add(root)
                a0,a1=rec['logp'];v=sum(a1)-sum(a0)
                assert v==rec['difference']
                values.append(v)
        assert sum(lengths)==m['raw']
        if tokens:assert visits==m['obs'] and len(prefixes)==m['count'] and len(outnodes)==m['positions']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as file:
            assert [int(k) for k in file]==layers
            for layer in file:
                h=file[layer]
                assert list(h.shape)==m['shape'] and h.dtype==np.float32 and np.isfinite(h).all()
                z=h.reshape(6,19,-1)[:,1::2].copy().reshape(6,3,3,-1)
                if layer=='0':assert np.all(z==z[0,0,0])
                vectors[layer].append(z)
    s=np.reshape(values,(-1,3,3,2));d=s[:,:,:,1];v=s[:,:,:,0];present=truth!=0
    ans=truth*d>EPS
    direct=np.where(present,v,-v)>EPS
    all6=(ans|~present).all(axis=(1,2))
    raw=assess(v,keys,truth); no_bias=assess(center(v),keys,truth)
    np.testing.assert_allclose(raw['margins'],no_bias['margins'],atol=1e-10)
    x=dict(resources=info,presence=raw,center=no_bias,direction=dict(correct=int(ans.sum()),
           tie=int((abs(d[present])<=EPS).sum()),missing_plus=int((d[~present]>EPS).sum()),missing_minus=int((d[~present]<-EPS).sum()),
           all6=aggregate(all6,keys),all15=aggregate(all6&direct.all(axis=(1,2)),keys),values=d.tolist()),layers={})
    for layer,h in vectors.items():
        score,norm=read_held(np.concatenate(h),keys,truth)
        x['layers'][layer]=dict(assess(score,keys,truth),norm=norm)
    print(key,'direct',raw['positive'],raw['negative'],raw['primary'],raw['match'],'dirs',x['direction']['correct'],'all',x['direction']['all15'])
    print('center',no_bias['primary'])
    for layer,t in x['layers'].items():print(layer,t['primary'],t['match'])
    return x


def controls(keys,y):
    pred=np.where(y==0,-1.,1.)
    scores={'lookup':pred,'frequency':np.ones_like(pred),'fixed':np.broadcast_to(1.-2.*np.eye(3),pred.shape),
            'add':np.broadcast_to(np.array([[0.,1.,2.],[10.,11.,12.],[20.,21.,22.]]),pred.shape)}
    details={k:assess(v,keys,y) for k,v in scores.items()}
    assert details['lookup']['primary']['both']==144 and details['fixed']['match']['both']==24
    assert details['frequency']['positive']==1728 and details['frequency']['negative']==0
    assert details['add']['match']['both']==details['add']['primary']['both']==0
    return {k:{i:j for i,j in r.items() if i not in ('values','local','margins')} for k,r in details.items()}


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser();a.add_argument('--tokens',action='store_true')
    a.add_argument('--controls',action='store_true')
    g=a.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args()
    rows,keys,truth=reference();ctrl=controls(keys,truth)
    if args.controls:print(ctrl['lookup']);sys.exit(0)
    for p,s in read(HERE/'执行封存.json')['files'].items():assert sha(HERE/p)==s
    obj=dict(controls=ctrl,models={k:evaluate(k,rows,keys,truth,args.tokens) for k in ['dec','qwen','bloom','smol']})
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(obj,f,indent=1,ensure_ascii=False,allow_nan=False)
    if args.check:assert read(args.check)==obj
