"""One source paragraph and four order crosses. Only run reads the model."""
from pathlib import Path
import sys,json,re
from collections import Counter
import contrast_roles as cf
from contrast_roles import D,C,r,MODEL,np,Tokenizer,sha,data,utc
SEAL=D/'先后与方向封存.json'
OUT=D/'先后与方向结果.json'
signs=np.array([[1,1],[-1,1],[-1,-1],[1,-1]],dtype=int)
a,b=signs.T
y=a*b
Z=np.stack([np.ones(4),a,b,y])
assert np.array_equal(Z@Z.T,4*np.eye(4))

def checkpins():
    assert data(cf.F)['pins']==cf.pins()
    assert sha(cf.OUT)=='7b5254eb141d60623580e1790ebe298c4fa34a19cd68bc3991e59e4c0d7bba4f'
    return {p.name:sha(p)for p in [Path(__file__),D/'先后与方向前.md',cf.OUT,cf.F]}

def cases():
    src=data(C/'pack.json')['w17']['p'][9]
    assert sha(MODEL/'tokenizer.json')==data(C/'qwen.json')['hashes']['tokenizer.json']
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    tk.no_padding()
    tk.no_truncation()
    enc=lambda s:tk.encode(s,add_special_tokens=False)
    nouns=['income inequality','tourism development']
    def phrase(i,j):
        left,right=nouns[::int(i)]
        return ('from '+left+' to '+right if j==1 else 'to '+left+' from '+right)
    words=[phrase(i,j)for i,j in signs]
    assert words[0]in src and len(set(words))==4
    entries=[]
    lines=[]
    def role(s):
        p=r'(income inequality|tourism development)'
        left,=re.findall('from '+p,s)
        right,=re.findall('to '+p,s)
        assert left!=right
        return 1 if left==nouns[0] else -1
    for j,x in enumerate(words):
        z=src.replace(words[0],x,1)
        row=enc(z)
        for n in (169,193):
            prefix=z[:row.offsets[n-1][1]]
            assert enc(prefix).ids==row.ids[:n] and x in prefix
            intro='uni-directional causality running '
            assert prefix.count(intro)==(1 if n==169 else 2)
            clause=prefix.split(intro,1)[1].split('.',1)[0]
            assert role(clause)==y[j] and clause==x
        lines.append(row.ids[:193])
    queries=['The relationship runs '+x+'.'for x in words]
    for j,query in enumerate(queries):assert role(query)==y[j]
    answers=[enc(q).ids for q in queries]
    for batch in (lines,answers):
        assert all(Counter(x)==Counter(batch[0])for x in batch)
    assert all(x[-24:]==lines[0][-24:]for x in lines)
    assert all(Counter(x[145:169])==Counter(lines[0][145:169])for x in lines)
    changes=[[k for k,(u,v)in enumerate(zip(lines[0],row,strict=True))if u!=v]for row in lines]
    assert changes==[[],[164,165,167,168],[163,164,165,166,167,168],[163,166]]
    return [r.Entry(np.array(x,dtype=np.int64))for x in lines+answers],queries,changes

def decompose(sim):
    scores=np.array(sim)
    assert scores.shape==(4,4)
    ds=[scores[:,0]-scores[:,1],scores[:,2]-scores[:,3]]
    ds.append((ds[0]+ds[1])/2)
    ans=[]
    for g in ds:
        co=Z@g/4
        assert np.max(abs(Z.T@co-g))<1e-12
        c,A,B,J=co
        upper=min(g[y==1])
        lower=max(g[y==-1])
        assert abs((upper-lower)/2-(J-max(abs(A),abs(B))))<1e-12
        assert abs((g*y).min()-(J+min(c-abs(A+B),-c-abs(A-B))))<1e-12
        ans.append(dict(delta=g.tolist(),coef=co.tolist(),gap=float(upper-lower),worst=float((g*y).min()),
                        ok=int((g*y>1.e-6).sum()),by_order=[float(J+A),float(J-A)]))
    return ans

def run():
    assert not OUT.exists()
    meter=r.ResourceMonitor()
    assert meter._sample()>=2820*2**20
    assert data(SEAL)['pins']==checkpins()
    entries,q,diff=cases()
    path,=MODEL.glob('*.safetensors')
    assert sha(path)==r.base.HASH['qwen']
    assert sha(MODEL/'config.json')==data(C/'qwen.json')['hashes']['config.json']
    tree=r.build_batch_tree([(v,i)for i,v in enumerate(entries)])
    assert len(entries)==8 and len(tree.ids)<=1000
    with path.open('rb')as f:
        w=r.base.Weights(f,'qwen')
        fam,bloom,n,eps=r.validate_config(data(MODEL/'config.json'),'qwen',w)
        assert fam and not bloom and n==24
        vocab,cache=r.read_embeddings(w,entries,meter)
        take=np.searchsorted(vocab,tree.ids)
        assert np.array_equal(vocab[take],tree.ids)
        x=cache[take]
        layers={0:x}
        for j in range(12):
            meter.check()
            x=r.base.decoder_block(tree,x,lambda k:w('layers.'+str(j)+'.'+k),True,j%4!=3,eps)
            assert x.shape==(len(tree.ids),1024)and np.isfinite(x).all()
            meter.check()
        layers[12]=x
    report={}
    def norm(z):return z/np.linalg.norm(z,axis=-1,keepdims=True)
    for n,x in layers.items():
        parts=[x[i:j].astype('f8')for i,j,k in tree.ranges]
        Y=norm(np.stack([u.mean(0)for u in parts[4:]]))
        result={}
        for cut in [169,193]:
            X=norm(np.stack([u[cut-24:cut].mean(0)for u in parts[:4]]))
            S=X@Y.T
            ref=data(cf.OUT)['cases']['358']['layers'][str(n)]['cuts'][str(cut)]['scores'][0]['sim']
            err=float(np.max(abs(S[:2,:2]-ref)))
            result[str(cut)]=dict(sim=S.tolist(),prevError=err,metrics=decompose(S),
                  xcorr=np.linalg.norm(Z@X/4,axis=1).tolist(),ycorr=np.linalg.norm(Z@Y/4,axis=1).tolist())
        report[str(n)]=result
    meter.check()
    r.write_json_exclusive(OUT,dict(when=utc(),seal=sha(SEAL),queries=q,diff=diff,tokens=len(tree.ids),
        seconds=cf.time.monotonic()-meter.start,peak=meter.peak_mib,free=meter.min_free_mib,layers=report))

def check():
    assert checkpins()==data(SEAL)['pins']
    o=data(OUT)
    assert sha(SEAL)==o['seal']
    entries,q,diff=cases()
    assert o['queries']==q and o['diff']==diff
    print('budget',o['tokens'],o['seconds'],o['peak'],o['free'])
    for layer,items in o['layers'].items():
        for cut,row in items.items():
            print(layer,cut,'error',row['prevError'],'X',np.round(row['xcorr'],7),'Y',np.round(row['ycorr'],7))
            scores=decompose(row['sim'])
            assert scores==row['metrics']
            for i,t in enumerate(scores):
                print(i+1,'delta',np.round(t['delta'],7),'C,A,B,J',np.round(t['coef'],7),
                      'sep',round(t['gap'],8),'ok',t['ok'],'paired by order',np.round(t['by_order'],8))
                if layer=='0': assert max(abs(np.array(t['delta'])))<1.e-10
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    if sys.argv[1]=='seal':
        assert not SEAL.exists() and not OUT.exists()
        vs,q,diff=cases()
        print(q,diff)
        r.write_json_exclusive(SEAL,dict(utc=utc(),pins=checkpins()))
    elif sys.argv[1]=='run':run();check()
    elif sys.argv[1]=='check':check()
    else:raise SystemExit('seal | run | check')
