"""Post-hoc: recover cases, and pool two identical caption strings. No new model calls."""
from pathlib import Path
import sys,json,math
from collections import defaultdict
from fractions import Fraction
import cue_job as job
import numpy as np
D=Path(__file__).resolve().parent
def read(name):
    return json.loads((D/name).read_bytes())
def sha(name):
    return job.digest(D/name)
def top(v):
    return [i for i,x in enumerate(v) if x>=max(v)-1e-8]
def ranks(v,drop=-1):
    return [sum(t>=x-1e-8 for j,t in enumerate(v) if j!=drop) for x in v]
def delta(x,y,u,v):
    return (x[u]-x[v])-(y[u]-y[v])
def main():
    pool=read('统一排名复核.json')
    sw=read('同词换位复核.json')
    assert sha('统一排名复核.json')=='cbfcc2db893b233503bbefbf0662c4907a0d4464ece84f94c36d1acb392357ac'
    assert sha('同词换位复核.json')==pool['hashes']['同词换位复核.json']
    assert sha('同词换位程序1/output/cues.json')==sw['meta']['cues.json']
    assert sha('自动选词程序1/output/cues.json')=='e6a91c570df99af717be88d52cf63abfcb53ff6f2398cb4da8cfbc3446cbdc30'
    paths=job.inputs()
    pack=read('原位续接/pack.json')
    occ=read('自动选词程序1/output/cues.json')
    fused=read('同词换位程序1/output/cues.json')
    rows=sw['rows']
    raw=[v['scores']['h12']for v in occ]
    baseline=[v['scores']['T']for v in fused]
    out=[]
    assert sum(len(z['columns'])-1 for z in pool['pairs'])==1814
    for z in pool['pairs']:
        x=z['signs']['pT'][0][0]
        y=z['signs']['pr12'][0][0]
        if x==y:continue
        i,j,u,v=[z[k]for k in ('i','j','u','v')]
        assert [u,v]==[rows[i]['g'],rows[j]['g']]
        d=delta(baseline[i],baseline[j],u,v)
        q=delta(raw[i],raw[j],u,v)
        variants=[]
        for k,c in enumerate(z['columns']):
            r,s=ranks(raw[i],c),ranks(raw[j],c)
            vote=delta(*([Fraction(1,12+t)for t in seq]for seq in (r,s)),u,v)
            result=d+float(vote)
            sign=int(result>1e-8)-int(result< -1e-8)
            assert sign==z['signs']['pr12'][1][k]
            if c==-1 or sign!=y:
                variants.append([c,r[u],r[v],s[u],s[v],str(vote),result])
        out.append(dict(doc=z['doc'],i=i,j=j,u=u,v=v,raw=q,text=d,change=y-x,
                        original=[rows[t]['choices']['T']for t in (i,j)],
                        free=[rows[t]['choices']['T12']for t in (i,j)],variants=variants))
    gains=[r for r in out if r['change']>0]
    assert len(gains)==5 and len(out)==7
    assert all(a!=[g] for t in gains for a,g in zip(t['free'],(t['u'],t['v'])))
    assert sum(len(r['variants'])>1 for r in gains)==4
    repeated=[]
    seg=0
    for doc,item in pack.items():
        seg+=len(item['p'])
        key=defaultdict(list)
        for k,title in enumerate(item['f']):key[title].append(k)
        for title,cols in key.items():
            if len(cols)>1:repeated.append([doc,seg,cols,title])
        seg+=len(item['f'])
    assert len(repeated)==1
    doc,start,cols,title=repeated[0]
    assert doc=='t08' and cols==[6,8]
    off=read('原位续接/tap.json')['offsets']
    def mean(f,idx):
        f.seek(idx[0]*4096)
        x=np.frombuffer(f.read(len(idx)*4096),dtype='<f4').reshape(-1,1024)
        x=x.mean(0,dtype='float64')
        return x
    def unit(x):return x/math.sqrt(float(x@x))
    adjusted={}
    with paths['qwen-h12.bin'].open('rb')as f:
        heads=np.stack([mean(f,range(off[start+c],off[start+c+1])) for c in cols])
        common=unit(heads.mean(0))
        p0=start-len(pack[doc]['p'])
        for i,rec in enumerate(occ):
            if rec['doc']!=doc or not rec['tok']:continue
            pos=off[p0+rec['p']]
            u=unit(mean(f,[pos+t for t in rec['tok']]))
            assert max(abs((unit(heads[j])@u)-raw[i][c]) for j,c in enumerate(cols))<1e-12
            a=list(raw[i])
            for c in cols:a[c]=float(u@common)
            adjusted[i]=a
    best=[i for i,x in enumerate(baseline) if len(top(x))>1]
    assert best==[412] and top(baseline[412])==[6,8]
    snapshot={}
    assert sha('统一排名程序1/output/cues.json')==pool['hashes']['cues.json']
    vm=read('统一排名程序1/output/cues.json')[doc]
    for k in ['pp12','pr12','rp12','rr12']:
        adj_pool=[x for a in adjusted.values()for x in a]
        changed=[]
        base_index=next(i for i,r in enumerate(occ) if r['doc']==doc)
        text=vm['paper' if k[0]=='p' else 'row'][0][0]
        for i,a in adjusted.items():
            poolx=adj_pool if k[1]=='p' else a
            score=[s+1/(12+sum(t>=v-1e-8 for t in poolx)) for s,v in zip(text[i-base_index],a)]
            prior=[t+v for t,v in zip(text[i-base_index],vm['paper' if k[1]=='p' else 'row'][0][2][i-base_index])]
            if top(score)!=top(prior):changed.append([i,rows[i]['g'],top(prior),top(score)])
        snapshot[k]=changed
    spreads=[abs(raw[i][6]-raw[i][8]) for i in adjusted]
    return dict(cases=out,duplicate=repeated[0],affected=len(adjusted),above=sum(x>1e-8 for x in spreads),
                 max_spread=max(spreads),tie=best,new=snapshot,hashes={p:sha(p)for p in ['pool_cases.py',
                 '统一排名复核.json','同词换位复核.json','自动选词程序1/output/cues.json','统一排名程序1/output/cues.json']})
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['make'],['check'])
    result=main()
    data=(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n').encode()
    file=D/'改正与同文复核.json'
    if sys.argv[1]=='make':
        with file.open('xb')as f:f.write(data)
    assert file.read_bytes()==data
    print({k:v for k,v in result.items() if k not in ('cases','hashes')})
    for v in result['cases']:print(v['doc'],v['i'],v['j'],v['variants'][:2],v['free'])
