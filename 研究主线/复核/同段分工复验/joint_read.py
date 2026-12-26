"""One small dev pilot on the same paragraph. True trie sharing, outputs kept separate."""
import sys
from pathlib import Path
import contrast_roles as cf
from contrast_roles import r,MODEL,D,C,np,sha,utc,Tokenizer,data
from collections import Counter
from dual_verify import variants
S=D/'邻句干扰封存.json'
O=D/'邻句干扰结果.json'
cuts=(169,181,186,193,210)
def pins():
    assert cf.pins()==data(cf.F)['pins']
    assert sha(D/'先后与方向结果.json')=='02a0880a6ebebd7d52b19854febcc66a7eae270514514c4ff8c2253ce0218e95'
    assert sha(D/'两处方向程序1/output/cues.json')=='a0ccff06ed4566dd4bc4e11683e845f71b61d7069b7f0ccaed5ec3a5f058b3d3'
    return {p.relative_to(D).as_posix():sha(p) for p in [Path(__file__),cf.F,D/'邻句干扰前.md',D/'先后与方向结果.json',D/'dual_job.py',D/'dual_verify.py',D/'两处方向程序1/output/cues.json']}
def cases():
    for name in ('tokenizer.json','config.json'):
        assert sha(MODEL/name)==data(C/'qwen.json')['hashes'][name]
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    tk.no_truncation()
    tk.no_padding()
    slots,sources=variants()
    queries=['The relationship runs '+' '.join(slots[i*4][:4])+'.' for i in range(4)]
    queries+=['The relationship runs '+' '.join(slots[i][4:])+'.' for i in range(4)]
    assert queries[:4]==data(D/'先后与方向结果.json')['queries']
    enc=lambda s:tk.encode(s,add_special_tokens=False)
    sequences=[]
    raw=data(D/'两处方向程序1/output/cues.json')['qwen']
    for i,s in enumerate(sources):
        a=enc(s)
        assert [a.ids[t] for t in raw['vary']]==raw['values'][i]
        for n in cuts:
            assert enc(s[:a.offsets[n-1][1]]).ids==a.ids[:n]
        sequences.append(a.ids[:max(cuts)])
    sequences.extend([enc(q).ids for q in queries])
    for group in [sequences[:16],sequences[16:20],sequences[20:]]:
        assert all(Counter(x)==Counter(group[0]) for x in group)
    assert [len({tuple(x[n-24:n])for x in sequences[:16]})for n in cuts]==[4,4,16,4,1]
    addr={}
    paths=[]
    for row in sequences:
        route=[]
        for t in range(1,len(row)+1):
            key=tuple(row[:t])
            route.append(addr.setdefault(key,len(addr)))
        paths.append(route)
    assert len(addr)<=900
    ids=np.array([s[-1] for s in addr],dtype='int64')
    parent=np.array([addr.get(s[:-1],-1)for s in addr],dtype='int64')
    pos=np.array([len(s)-1 for s in addr],dtype='int64')
    mask=np.ones((len(ids),len(ids)),dtype=bool)
    for path in paths:
        for i,u in enumerate(path):
            mask[u,path[:i+1]]=False
    for row,path in zip(sequences,paths,strict=True):
        assert ids[path].tolist()==row and parent[path].tolist()==[-1]+path[:-1]
        assert pos[path].tolist()==list(range(len(row)))
        for i,u in enumerate(path):assert np.flatnonzero(~mask[u]).tolist()==path[:i+1]
    entries=[r.Entry(np.array(x,dtype='int64'))for x in sequences]
    return entries,r.BatchTree(ids,pos,parent,Counter(parent),mask,[]),paths,queries
def norm(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def project(x,paths):
    y=norm(np.stack([x[p].astype('f8').mean(0)for p in paths[16:]]))
    report={}
    for cut in cuts:
        z=norm(np.stack([x[p[cut-24:cut]].astype('f8').mean(0)for p in paths[:16]]))
        sim=z@y.T
        assert sim.shape==(16,8) and np.isfinite(sim).all()
        report[cut]=sim.tolist()
    return report
def run():
    assert not O.exists() and data(S)['pins']==pins()
    meter=r.ResourceMonitor()
    assert meter._sample()>=2820*2**20
    entries,tree,paths,qs=cases()
    weight,=MODEL.glob('*.safetensors')
    assert sha(weight)==r.base.HASH['qwen']
    meter.check()
    with weight.open('rb')as f:
        w=r.base.Weights(f,'qwen')
        fam,bloom,n,eps=r.validate_config(data(MODEL/'config.json'),'qwen',w)
        assert fam and not bloom and n==24
        ids,cache=r.read_embeddings(w,entries,meter)
        take=np.searchsorted(ids,tree.ids)
        assert np.array_equal(ids[take],tree.ids)
        x=cache[take]
        out={0:project(x,paths)}
        for j in range(12):
            meter.check()
            x=r.base.decoder_block(tree,x,lambda k:w('layers.'+str(j)+'.'+k),True,j%4!=3,eps)
            assert x.shape==(len(tree.ids),1024) and np.isfinite(x).all()
            meter.check()
        out[12]=project(x,paths)
        size=w.count
    meter.check()
    r.write_json_exclusive(O,dict(when=utc(),seal=sha(S),queries=qs,unshared=sum(map(len,paths)),nodes=len(tree.ids),bytes=size,
        seconds=cf.time.monotonic()-meter.start,peak=meter.peak_mib,free=meter.min_free_mib,layers=out))
def metrics(m,target):
    # First axis is the target. Second axis indexes the other clause.
    sim=m[:,target*4:target*4+4]
    g=((sim[:,0]-sim[:,1]+sim[:,2]-sim[:,3])/2).reshape(4,4)
    return g.T.copy()if target else g.copy()
def stats(g):
    y=np.array([[1],[-1],[1],[-1]])
    ok=g*y>1e-6
    spread=lambda x:x[::2].min(0)-x[1::2].max(0)
    total=lambda x:float(x[::2].min()-x[1::2].max())
    flip=(g.min(1)<-1e-6)&(g.max(1)>1e-6)
    return dict(ok=int(ok.sum()),zero=int((abs(g)<=1e-6).sum()),robust=int(ok.all(1).sum()),flip=int(flip.sum()),
        by_col=np.round(1.e6*spread(g),3).tolist(),gap=round(1.e6*total(g),3),demean=round(1.e6*total(g-g.mean(0)),3))
def check():
    o=data(O)
    assert data(S)['pins']==pins() and sha(S)==o['seal']
    entries,tree,paths,qs=cases()
    assert o['queries']==qs and o['nodes']==len(tree.ids) and o['unshared']==sum(map(len,paths))
    print({k:v for k,v in o.items()if k not in ('queries','layers','seal')})
    ref=data(D/'先后与方向结果.json')
    assert set(o['layers'])=={'0','12'}
    for level,layer in o['layers'].items():
        assert list(map(int,layer))==list(cuts)
        for key,raw in layer.items():
            cut=int(key)
            m=np.array(raw)
            assert np.isfinite(m).all() and m.shape==(16,8)
            if cut in (169,193):
                err=float(np.max(abs(m[::4,:4]-np.array(ref['layers'][level][key]['sim']))))
                print('old max diff',level,cut,err)
                assert err<1.e-5
            f,s=[metrics(m,z)for z in (0,1)]
            if cut<186:assert np.max(abs(m.reshape(4,4,8)-m.reshape(4,4,8)[:,0:1]))<1.e-12
            if level=='0':
                assert np.max(abs(f))+np.max(abs(s))<1.e-10
                continue
            print(cut,1,stats(f))
            if cut>=186:
                print(cut,2,stats(s))
                y=np.array([[1],[-1],[1],[-1]])
                print('both',int(((f*y>1.e-6)&(s*y>1.e-6).T).sum()))
            if cut==193:print('g micro',np.round(f*1.e6,2),np.round(s*1.e6,2))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    if sys.argv[1]=='seal':
        assert not O.exists()
        e,tree,p,q=cases()
        print('nodes',len(tree.ids),sum(map(len,p)))
        r.write_json_exclusive(S,dict(utc=utc(),pins=pins()))
    elif sys.argv[1]=='run':run();check()
    elif sys.argv[1]=='check':check()
    else:raise SystemExit('seal | run | check')
