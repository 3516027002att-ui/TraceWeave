"""Review native lengths, schedules, duplicate controls and score matrices without reading the mapping."""
from check_scores_input import *
from itertools import combinations
sys.path.insert(0,str(HERE.parent))
import four_readers as base
def group(k):return Path('分段甲' if k in ['qwen','bloom'] else '分段乙')
def ranking(k):return Path(k+'排序'+('续' if k=='dec' else ''))
def merged(x,txt):
    a=x.copy()
    for t,count in Counter(txt).items():
        if count<2:continue
        inds=[i for i,y in enumerate(txt)if y==t]
        a[inds]=a[inds].mean(axis=0)
    return a
def top(x,n):return set(np.argsort(-x.ravel(),kind='stable')[:n].tolist())
def check(k):
    data=material()
    directory=group(k)
    path=directory/(k+'.npz')
    rec=read(directory/(k+'.json'))
    scores=ranking(k)/(k+'.npz')
    log=read(ranking(k)/(k+'.json'))
    verify(k+'-读数.json');verify(str(ranking(k))+'封存.json')
    assert log['input_sha256']=={'text.npz':sha('文字排序/text.npz'),'pack.json':sha('pack.json'),'vectors.npz':sha(path)}
    assert log['output_sha256']=={k+'.npz':sha(scores)} and log['total_entries']==648
    root=(Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1'))/base.FOLDERS[k]
    for p in (HERE/'pack.json',HERE/'runner.py',HERE.parent/'four_readers.py',root/'config.json',root/'tokenizer.json'):
        assert sha(p)==rec['hashes'][p.name]
    assert rec['key']==k and base.HASH[k] in rec['hashes'].values() and rec['arrays']==sha(path)
    tok=Tokenizer.from_file(str(root/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    tokens=[tuple(tok.encode(s,add_special_tokens=False).ids) for doc in data.values() for it in doc.values()for s in it]
    lens=list(map(len,tokens))
    assert lens==rec['lengths'] and len(lens)==648
    split=[];pos=[];i=0
    while i<len(lens):
        j=i+1
        while j<len(lens) and sum(lens[i:j+1])<=1536:j+=1
        pos.extend((len(split),t-i)for t in range(i,j));split.append(j-i);i=j
    assert split==rec['batches']
    layers=(0,1,16,32) if k=='smol' else (0,1,12,24)
    times=(directory/(k+'.log')).read_text('utf8').splitlines()
    assert times[-1].startswith('done time=') and len(times)-1==len(split)*layers[-1]
    for it,line in enumerate(times[:-1]):
        batch=it%len(split)
        start=sum(split[:batch])
        assert line.startswith('batch %d/%d entries=%d tokens=%d '%(batch+1,len(split),split[batch],sum(lens[start:start+split[batch]])))
    duplicates=[(i,j) for i,j in combinations(range(648),2) if tokens[i]==tokens[j]]
    assert (25,38) in duplicates and tokens[24]!=tokens[37]
    total=dict(tokens=sum(lens),seconds=rec['seconds'],peak=rec['peak_mib'],low=rec['min_free_mib'],batches=len(split),
        duplicates=[(a,b,pos[a],pos[b])for a,b in duplicates],layers={},matrices=0,cells=0,maxerr=0,rank_changes=[])
    with np.load(path)as features,np.load(scores)as result,np.load('文字排序/text.npz')as text,np.load('小批再读/'+k+'-sample.npz')as small:
        assert sorted(features.files)==sorted([m+str(l)for m in 'ml' for l in layers])==sorted(small.files)
        for h in features.files:
            x=features[h]
            assert x.shape==(648,960 if k=='smol' else 1024) and np.isfinite(x).all()
            assert x.dtype==('float32' if h.startswith('l')else 'float64')
            q=x.astype(float)
            baseerr=np.max(np.linalg.norm(q[:split[0]]-small[h].astype(float),axis=1)/np.maximum(1e-20,np.linalg.norm(q[:split[0]],axis=1)))
            rel=[float(np.linalg.norm(q[a]-q[b])/max(np.linalg.norm(q[a]),np.linalg.norm(q[b]),1e-20)) for a,b in duplicates]
            total['layers'][h]=dict(sample_max=float(baseerr),max=max(rel),pair_25_38=rel[duplicates.index((25,38))])
            if h[1:]=='0':assert max(rel)==baseerr==0
            assert max(rel)<1e-4 and baseerr<1e-4
            i=0
            for key,val in data.items():
                j=i+24+len(val['f'])
                p,f=q[i:i+24],q[i+24:j]
                T=text[key+'_T']
                if h=='m0':compare(result,key+'_T',T,total)
                raw=cos(p,f)
                z=lambda m:m-m.mean(axis=0)
                cen=cos(z(p),z(f))
                mix=T+vote(cen)
                for name,arr in [(h+'raw',raw),(h+'c',cen),('T'+h,mix)]:
                    compare(result,key+'_'+name,arr,total)
                if any(len(set(t))<len(t) for t in val.values()):
                    p1=merged(p,val['p']);f1=merged(f,val['f'])
                    c=cos(z(p1),z(f1))
                    for name,other in [(h+'raw',cos(p1,f1)),(h+'c',c),('T'+h,T+vote(c))]:
                        old=result[key+'_'+name]
                        for n in (6,12,24):
                            a,b=top(old,n),top(other,n)
                            if a!=b:total['rank_changes'].append([key,name,n,sorted(a-b),sorted(b-a)])
                i=j
            assert i==648
        assert total['matrices']==len(result.files)==25*len(data)
    return total
if __name__=='__main__':
    assert __debug__
    for k in sys.argv[1:]:
        out=check(k)
        print(k,out['tokens'],out['batches'],len(out['duplicates']),max(e['max']for e in out['layers'].values()),out['maxerr'],len(out['rank_changes']))
        p=Path(k+'-分段核对.json')
        if p.exists():assert read(p)==json.loads(json.dumps(out))
        else:
            with p.open('x',encoding='utf8')as f:json.dump(out,f,indent=1)
