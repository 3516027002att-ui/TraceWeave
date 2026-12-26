"""Two seen counterfactual pairs. Fixed Qwen features. Keep all outcomes, including failures."""
from pathlib import Path
from collections import Counter
import csv,json,sys,re,os,time,hashlib
from xml.etree import ElementTree as ET
from datetime import datetime,timezone

D=Path(__file__).resolve().parent
C=D/'原位续接'
sys.path.insert(0,str(C))
import runner as r
import numpy as np
from tokenizers import Tokenizer
assert Path(r.__file__).parent==C and Path(r.base.__file__).parent==C
MODEL=Path('D:/model/OpenO1')/r.base.FOLDERS['qwen']
r.LOW_FREE_MIB=2000
r.PEAK_LIMIT_MIB=780
r.PAUSE_SECONDS=0
r.MAX_SECONDS=180
F=D/'同袋换义封存.json'
OUT=D/'同袋换义结果.json'
sha=r.sha256_file
tasks={
119:dict(roles=[['2008','2020'],['2002','2008']],template=['The period runs from {} to {}.','The period ends in {1} and starts in {0}.'],cuts=[64,68],doc='u18',xml='前两类补取/u18.xml'),
358:dict(roles=[['income inequality','tourism development'],['tourism development','income inequality']],template=['The relationship runs from {} to {}.','The outcome is {1} and the predictor is {0}.'],cuts=[169,193],doc='w17',xml='取材/w17.xml')}
def utc():return datetime.now(timezone.utc).isoformat()
def pins():
    names=[Path(__file__),D/'同袋换义前.md',D/'三套段号.tsv',D/'文字丢词复核.json',D/'文字丢词程序1/output/cues.json',
           C/'runner.py',C/'four_readers.py',C/'tap.json',C/'pack.json',C/'qwen.json',*[D/t['xml'] for t in tasks.values()]]
    return {p.relative_to(D).as_posix():sha(p)for p in names}
def data(p):return json.loads(p.read_bytes())
def source():
    old=data(C/'qwen.json')
    H=old['hashes']
    assert sha(C/'qwen.json')=='8bc263277ca012597ba3010bae75b89b784a36e8ada7dc263cbcdd1a25269270'
    for f in ('runner.py','four_readers.py','pack.json'):assert sha(C/f)==H[f]
    for f in ('tokenizer.json','config.json'):assert sha(MODEL/f)==H[f]
    assert sha(D/'文字丢词复核.json')=='689ed7ec5acf9798f991d00e51f6381235f92706d6bfa3cf0ec8d8512f68b2cf'
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    tk.no_padding()
    tk.no_truncation()
    seq=lambda x:tk.encode(x,add_special_tokens=False)
    pack=data(C/'pack.json')
    offsets=data(C/'tap.json')['offsets']
    with (D/'三套段号.tsv').open(encoding='utf8')as f:marks=list(csv.DictReader(f,delimiter='\t'))
    entries=[]
    report={}
    for i,w in tasks.items():
        d=w['doc']
        z=marks[i]
        assert z['doc']==d and int(z['global'])==i
        p=int(z['p'])
        src=pack[d]['p'][p]
        t=ET.parse(D/w['xml'])
        orig=' '.join(''.join(t.find('.//body').findall('.//p')[int(z['body_p'])].itertext()).split())
        pat=['from '+a+' to '+b for a,b in w['roles']]
        assert pat[0] in orig and src.count(pat[0])==1 and pat[1] not in src
        if i==119:
            table=next(a for a in t.findall('.//table-wrap')if a.get('id')==z['rid'])
            years=[int(''.join(row[0].itertext()))for row in table.findall('.//tr')[1:]]
            assert years==list(range(2008,2021))
        pos=0
        for key,obj in pack.items():
            if key==d:break
            pos+=len(obj['p'])+len(obj['f'])
        offset=offsets[pos+p]
        assert offsets[pos+p+1]-offset==len(seq(src).ids)
        scripts=[src,src.replace(*pat,1)]
        allids=[seq(s)for s in scripts]
        near,far=w['cuts']
        def sliced(j,cut):
            y=allids[j]
            end=y.offsets[cut-1][1]
            s=scripts[j][:end]
            ids=seq(s).ids
            assert ids==y.ids[:cut]and len(ids)==cut and pat[j]in s
            return ids
        texts=[sliced(j,far)for j in range(2)]
        assert all(sliced(j,near)==texts[j][:near]for j in range(2))
        assert all(Counter(texts[0][:e])==Counter(texts[1][:e]) for e in (near,far))
        assert texts[0][-24:]==texts[1][-24:]
        assert all(s.count(pat[j])==1 for j,s in enumerate(scripts))
        for fmt in w['template']:
            pair=[seq(fmt.format(a,b)).ids for a,b in w['roles']]
            assert Counter(pair[0])==Counter(pair[1]) and pair[0]!=pair[1]
            texts.extend(pair)
        diff=[n for n,(a,b)in enumerate(zip(*texts[:2],strict=True))if a!=b]
        report[str(i)]=dict(start=len(entries),offset=offset,roles=w['roles'],templates=w['template'],cuts=w['cuts'],diff=diff,
            near_bag=Counter(texts[0][near-24:near])==Counter(texts[1][near-24:near]),
            cue_hash=hashlib.sha256(json.dumps(texts).encode()).hexdigest())
        entries.extend(r.Entry(np.array(x,dtype=np.int64))for x in texts)
    assert len(entries)==12 and sum(x.length for x in entries)<=1000
    return entries,report

def run():
    assert not OUT.exists()
    m=r.ResourceMonitor()
    assert m._sample()>=2820*2**20
    seal=data(F)
    assert pins()==seal['pins']
    entries,report=source()
    m.check()
    path,=MODEL.glob('*.safetensors')
    assert sha(path)==r.base.HASH['qwen']==data(C/'qwen.json')['hashes'][path.name]
    tree=r.build_batch_tree([(z,i) for i,z in enumerate(entries)])
    n=len(tree.ids)
    taps={}
    with path.open('rb')as h:
        w=r.base.Weights(h,'qwen')
        fam,bloom,layers,eps=r.validate_config(data(MODEL/'config.json'),'qwen',w)
        assert fam and not bloom and layers==24
        vocab,cache=r.read_embeddings(w,entries,m)
        idx=np.searchsorted(vocab,tree.ids)
        assert np.array_equal(vocab[idx],tree.ids)
        x=cache[idx]
        taps[0]=x
        for j in range(12):
            m.check()
            def get(k):return w('layers.'+str(j)+'.'+k)
            x=r.base.decoder_block(tree,x,get,True,j%4!=3,eps)
            assert x.shape==(n,1024)and np.isfinite(x).all()
            m.check()
        taps[12]=x
    tapinfo=data(C/'tap.json')
    def unit(x):return x/np.linalg.norm(x)
    for i,t in report.items():
        t['layers']={}
        for layer,allx in taps.items():
            m.check()
            parts=[allx[u:v].astype(np.float64) for u,v,_ in tree.ranges[t['start']:t['start']+6]]
            f=C/f'qwen-h{layer}.bin'
            assert sha(f)==tapinfo['sha256'][f.name]
            with f.open('rb') as h:
                h.seek(4096*t['offset'])
                old=np.fromfile(h,dtype='<f4',count=parts[0].size).reshape(parts[0].shape)
            err=float(np.max(np.abs(old-parts[0])))
            l=dict(cache_error=err,cuts={})
            for cut in t['cuts']:
                u=np.stack([unit(x[cut-24:cut].mean(0)) for x in parts[:2]])
                l['cuts'][str(cut)]=a=dict(gap=float(np.linalg.norm(u[0]-u[1])),scores=[])
                for k in (2,4):
                    v=np.stack([unit(x.mean(0)) for x in parts[k:k+2]])
                    A=u@v.T
                    dif=[float(A[q,q]-A[q,1-q])for q in range(2)]
                    assert abs(sum(dif)-np.dot(u[0]-u[1],v[0]-v[1]))<1.e-12
                    if not layer: assert max(map(abs,dif))<1.e-10
                    a['scores'].append(dict(sim=A.tolist(),margins=dif,paired=sum(dif)))
            t['layers'][str(layer)]=l
    m.check()
    r.write_json_exclusive(OUT,dict(utc=utc(),seal=sha(F),tokens=n,bytes=w.count,peak=m.peak_mib,free=m.min_free_mib,
                                  seconds=time.monotonic()-m.start,cases=report))

def check():
    assert pins()==data(F)['pins']
    result=data(OUT)
    assert result['seal']==sha(F)
    entries,report=source()
    assert result['tokens']==sum(t.length for t in entries)
    print('budget',[(k,result[k])for k in ('tokens','bytes','peak','free','seconds')])
    for i,t in result['cases'].items():
        assert {k:v for k,v in t.items() if k!='layers'}==report[i]
        print('case',i,'diff',t['diff'],'near equal counts',t['near_bag'])
        for layer,l in t['layers'].items():
            print('layer',layer,'cache delta',l['cache_error'])
            for e,a in l['cuts'].items():
                print('cut',e,'distance',round(a['gap'],8))
                for j,v in enumerate(a['scores']):
                    s=v['sim']
                    x,y=s[0][0]-s[0][1],s[1][1]-s[1][0]
                    assert v['margins']==[x,y] and x+y==v['paired']
                    print('template',j+1,'margins/sum',*(round(k,9)for k in (x,y,x+y)),'both',min(x,y)>1.e-6)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    if sys.argv[1]=='seal':
        assert not F.exists() and not OUT.exists()
        entries,report=source()
        print('inputs',len(entries),sum(x.length for x in entries),[(i,x['diff'])for i,x in report.items()])
        r.write_json_exclusive(F,dict(utc=utc(),pins=pins()))
    elif sys.argv[1]=='run':run();check()
    elif sys.argv[1]=='check':check()
    else:raise SystemExit('seal | run | check')
