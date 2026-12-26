"""Before unsealing, rederive the complete native selection and pooling schedule from visible text."""
from mask import *
from itertools import groupby
from collections import Counter,defaultdict
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(HERE.parent))
import four_readers as base
def save(name,x):
    path=HERE/name
    if path.is_file():assert x==read(path),name
    else:
        with path.open('x',encoding='utf8')as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=1)
def raw(k):return Path('分组甲' if k in ('qwen','bloom') else '分组乙')
def doc_input():
    verify(HERE/'材料封存.json')
    pack=read('pack.json');local=read('局部.json')
    assert list(pack)==ALL==list(local)
    return pack,local
def bychar(s,enc):
    # Map each non-space character to the position of a visible word or to a mask.
    pos=0;spans=[None]*len(s);splits=[];n=0
    for w in s.split(' '):
        assert s[pos:pos+len(w)]==w and w
        if w==MARK:idx=-1;splits.append(n)
        else:idx=n;n+=1
        spans[pos:pos+len(w)]=[idx]*len(w)
        pos+=len(w)+1
    tok=[{i for i in spans[b:e]if i is not None}for b,e in enc.offsets]
    assert set.union(*tok)==set(range(n))|{-1}
    # A single BLOOM token can cover more than one whitespace-delimited punctuation group.
    assert all(len(ix)<=1 or -1 not in ix for ix in tok)
    res=[]
    for j in splits:
        for a,b in [(j-24,j+24),(j-24,j),(j,j+24),(0,n)]:
            res.append([z for z,ix in enumerate(tok)if -1 not in ix and any(a<=u<b for u in ix)])
    return res
def seal_reader():
    pack,_=doc_input();counts={}
    for k,v in pack.items():
        for tag in ('读前','交回'):
            for p,z in read(f'逐处阅读/{k}-{tag}.json')['files'].items():assert sha(p)==z
        rec=read(f'逐处阅读/{k}/run.json')
        assert rec['exit']==0 and rec['spec_sha256']==sha('逐处阅读.txt')
        assert (rec['provider'],rec['endpoint'],rec['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
        r=read(f'逐处阅读/{k}/result.json')
        assert isinstance(r,list)
        # No inspection of the proposals or their latent targets.
        counts[k]=[len(r),sum(p.count(MARK)for p in v['p']),rec['seconds']]
    save('逐处收件.json',counts)
    print(sum(z[0]for z in counts.values()),sum(z[1]for z in counts.values()))
def check_mini():
    _,local=doc_input()
    key_dir=Path('D:/model/OpenO1/sentence-transformers/all-MiniLM-L6-v2/1110a243fdf4706b3f48f1d95db1a4f5529b4d41')
    md=read('词句向量/log.json')
    for key,h in md['sha256'].items():
        path={'pack.json':Path('局部.json'),'result.npz':Path('词句向量/result.npz')}.get(key,key_dir/key)
        assert sha(path)==h
    tok=Tokenizer.from_file(str(key_dir/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    total=0;blocks=0
    with np.load('词句向量/result.npz')as z:
        for code,v in local.items():
            ls=[len(tok.encode(s,add_special_tokens=False).ids)for s in v['p']+v['f']]
            assert ls==md['inputs'][code]
            parts=z[code+'_parts'];start=0;results=[]
            for n in ls:
                w=[min(254,n-k)for k in range(0,n,254)]
                results.append(np.average(parts[start:start+len(w)],axis=0,weights=w))
                start+=len(w)
            total+=sum(ls);blocks+=start
            assert start==len(parts)
            a=np.array(results);n=len(v['p']);x=a[:n];y=a[n:]
            for key,b in [('p',x),('f',y),('cos',(x@y.T)/np.outer(np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1)))]:
                assert np.allclose(b,z[code+'_'+key],atol=1e-12,rtol=0)
    assert total==md['tokens'] and blocks==md['calls']
    print(total,blocks);save('词句核对.json',dict(tokens=total,blocks=blocks))
def check(k):
    pack,local=doc_input()
    verify(HERE/(k+'-读数.json'))
    root=(Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1'))/base.FOLDERS[k]
    path=raw(k);meta=read(path/(k+'.json'));info=read(path/(k+'-pool.json'))
    assert info['output']==sha(path/(k+'-pool.npz'))and info['module']==sha('pool.py')
    assert meta['arrays']==sha(path/(k+'.npz'))and meta['key']==k
    for p in (PRE/'runner.py',HERE.parent/'four_readers.py',Path('pack.json'),root/'tokenizer.json',root/'config.json'):
        assert sha(p)==meta['hashes'][p.name]
    assert base.HASH[k]in meta['hashes'].values()
    tok=Tokenizer.from_file(str(root/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    lens=[];plan=[];offsets=[0];caps=[];pairs=[];same=[];empty=[]
    for code,v in pack.items():
        for tag in ('p','f'):
            for s in v[tag]:
                enc=tok.encode(s,add_special_tokens=False)
                assert tok.decode(enc.ids,skip_special_tokens=False)==s
                start=offsets[-1]
                lens.append(len(enc.ids))
                if tag=='p':
                    lines=bychar(s,enc)
                    for i in range(0,len(lines),4):
                        x,l,r,a=lines[i:i+4]
                        assert x==l+r and set(x)<=set(a) and a==lines[3]
                        pairs.append((start+i,len(l),len(r)))
                        same.append((start+3,start+i+3))
                    empty.extend(start+i for i,t in enumerate(lines)if not t)
                else:
                    lines=[list(range(len(enc.ids)))];caps.append([len(lens)-1,start])
                plan.append(lines);offsets.append(start+len(lines))
    assert info['lengths']==meta['lengths']==lens and offsets==info['starts']and plan==info['plan']
    assert len(pairs)==287 and len(caps)==191 and len(empty)==13
    batches=[];ns=[];n=0;j=0
    for le in lens:
        if n+le>1536:batches.append(j);ns.append(n);n=0;j=0
        n+=le;j+=1
    batches.append(j);ns.append(n)
    assert batches==meta['batches']
    h=32 if k=='smol'else 24
    log=(path/(k+'.log')).read_text().splitlines()
    assert len(log)==len(batches)*h+3 and log[-1]=='pooled '+str(offsets[-1])and log[-2].startswith('done ')
    for i,line in enumerate(log[1:-2]):
        j=i%len(batches)
        assert line.startswith(f'batch {j+1}/{len(batches)} entries={batches[j]} tokens={ns[j]} ')
    maxerr=0.
    with np.load(path/(k+'.npz'))as src,np.load(path/(k+'-pool.npz'))as out:
        assert sorted(out.files)==sorted('m'+str(i)for i in (0,1,h//2,h))
        for name in out.files:
            v=out[name];a=src[name]
            assert v.dtype==np.float64 and v.shape==(offsets[-1],960 if k=='smol'else 1024)
            assert np.isfinite(v).all()and (v[empty]==0).all()
            assert all(np.array_equal(v[j],a[i])for i,j in caps)
            assert all(np.array_equal(v[i],v[j])for i,j in same)
            for i,l,r in pairs:
                if l+r:maxerr=max(maxerr,float(abs(v[i]-(l*v[i+1]+r*v[i+2])/(l+r)).max()))
    assert maxerr<1e-9
    stats=dict(sites=len(pairs),captions=len(caps),batches=len(ns),length=sum(lens),maxlen=max(lens),maxerr=maxerr,empty=len(empty),seconds=meta['seconds'],peak=info['peak'],low=meta['min_free_mib'])
    save(k+'-窗口核对.json',stats);print(k,stats)
if __name__=='__main__':
    assert __debug__
    for k in sys.argv[1:]:
        if k=='mini':check_mini()
        elif k=='free':seal_reader()
        else:check(k)
