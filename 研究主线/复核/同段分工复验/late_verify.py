"""Independently reconstruct every cut and score. Grade only after the submitted readouts are frozen."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import json,sys,re,math
from collections import defaultdict,Counter
from statistics import fmean
from pathlib import Path
from contextlib import ExitStack
import numpy as np
from tokenizers import Tokenizer
import late_job as job
from cue_verify import parse,digest,D,psutil
STEPS=[0,1,4,16,64,None]
METHODS=['h0','h12','words']
EPS=1e-8

def read_batch(folder):
    pins=job.verify()
    seal=D/'后读地址读前.json'
    assert parse(seal)['hash']==pins
    run=parse(folder/'run.json')
    rec=parse(folder/'output/receipt.json')
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    for r in (run,rec):assert not r['exit'] and not r.get('aborted') and not r.get('issue') and not r['extra']
    assert rec['unchanged'] and rec['run']==digest(folder/'run.json')
    paths=job.job.inputs()
    assert rec['inputs']==run['inputs']=={k:digest(p)for k,p in paths.items()}
    assert rec['source']==run['outputs']['cue.py']==digest(folder/'cue.py')
    assert rec['output']==digest(folder/'output/cues.json')
    assert all(v==pins[k] for k,v in run['files'].items())
    return paths,parse(folder/'output/cues.json'),{p.name:digest(p)for p in [Path(__file__),folder/'cue.py',folder/'run.json',
                folder/'output/receipt.json',folder/'output/cues.json',seal]}

def stem(x):
    if len(x)>4:
        if x.endswith('ies'):return x[:-3]+'y'
        if x.endswith('s') and not x.endswith('ss'):return x[:-1]
    return x

def words(text):
    return {stem(x.lower()) for x in re.split(r'[^A-Za-z]+',text) if len(x)>3}
def rank(a):
    return [i for i,y in enumerate(a)if y>=max(a)-EPS]
def points(paths,submitted):
    assert len(submitted)==637
    tokenizer=Tokenizer.from_file(str(paths['tokenizer.json']))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    def tokenize(t):return tokenizer.encode(t,add_special_tokens=False)
    offsets=parse(paths['tap.json'])['offsets']
    pack=parse(paths['pack.json'])
    def unit(f,start,stop):
        assert stop>start
        f.seek(4096*start)
        x=np.frombuffer(f.read((stop-start)*4096),dtype='<f4').reshape(stop-start,1024)
        z=x.sum(axis=0,dtype=np.float64)
        l=math.sqrt(z@z)
        return z/l if l else np.zeros(1024)
    maxi=0;cells=0;cursor=0
    details=[]
    with ExitStack()as resources:
        files=[resources.enter_context(paths[name].open('rb'))for name in ('qwen-h0.bin','qwen-h12.bin')]
        for d,v in pack.items():
            paras=v['p'];caps=v['f']
            titles=range(cursor+len(paras),cursor+len(paras)+len(caps))
            assert all(len(tokenize(t).ids)==offsets[k+1]-offsets[k]for t,k in zip(caps,titles))
            vecs=[np.stack([unit(f,offsets[k],offsets[k+1])for k in titles])for f in files]
            bags=[words(t) for t in caps]
            for paragraph,text in enumerate(paras):
                tokens=tokenize(text)
                base=offsets[cursor+paragraph]
                assert base+len(tokens.ids)==offsets[cursor+paragraph+1]
                markers=text.split('[REF]')
                pos=-5
                for mark,part in enumerate(markers[:-1]):
                    pos+=5+len(part)
                    assert text[pos:pos+5]=='[REF]'
                    limit=pos+5+len(markers[mark+1])
                    b=1+max(t for t,(lo,hi)in enumerate(tokens.offsets)if lo<pos+5 and hi>pos)
                    end=next((t for t,(lo,hi)in enumerate(tokens.offsets)if hi>limit),len(tokens.ids))
                    row=submitted[len(details)]
                    assert row[:5]==[d,paragraph,mark,b,end] and len(row)==6 and b<=end
                    reads=[]
                    for k,t in zip(STEPS,row[5],strict=True):
                        e=end if k is None else min(b+k,end)
                        stop=tokens.offsets[e-1][1]
                        ids=tokens.ids[:e]
                        ok=tokenize(text[:stop]).ids==ids
                        assert t[:3]==[e,stop,ok] and type(t[2]) is bool and len(t)==6
                        valid=[mat@unit(f,base+max(e-24,0),base+e)for mat,f in zip(vecs,files)]
                        q=words(tokenizer.decode(ids,skip_special_tokens=False))
                        valid.append([len(q & a)/math.sqrt(len(q)*len(a))if q and a else 0. for a in bags])
                        for x,y in zip(t[3:],valid,strict=True):
                            assert len(x)==len(y)==len(caps) and all(type(z)in(int,float) and math.isfinite(z)for z in x)
                            err=max(abs(a-bb)for a,bb in zip(x,y))
                            assert err<1e-11 and rank(x)==rank(y)
                            maxi=max(maxi,float(err));cells+=len(x)
                        reads.append((tuple(ids),ok,e-b,(end<len(tokens.ids)and (k is None or b+k>end)),stop))
                    details.append((d,paragraph,mark,pos,reads))
            cursor+=len(paras)+len(caps)
    assert len(details)==637 and cursor==len(offsets)-1
    return details,maxi,cells

def grade(rows,sites):
    tags=parse(D/'自动选词复核.json')['rows']
    assert digest(D/'answers.json')==parse(D/'材料封存.json')['files']['answers.json']
    answers=parse(D/'answers.json')
    dec=[];counts=Counter()
    for q,(d,p,m,start,reads)in zip(tags,sites,strict=True):
        assert (d,p,m,start)==tuple(q[z]for z in ('doc','p','m','at'))
        r=answers[d]['slots'][counts[d]]
        counts[d]+=1
        assert (r['j'],r['risk'],r['p'])==(q['gold'],q['risk'],p)
        dec.append(r['j'])
    collision=sorted(map(int,parse(D/'三处同文复核.json')['all']['examples']))
    assert len(collision)==68
    allids=range(len(rows))
    clean=[i for i in allids if not tags[i]['risk']]
    safe=[i for i in allids if all(t[1]for t in sites[i][4])]
    groups=[]
    raw=[];merged=[];changed=[]
    for j,k in enumerate(STEPS):
        by=defaultdict(list)
        for i in allids:by[sites[i][0],sites[i][4][j][0]].append(i)
        groups.append(by)
        picks=[[rank(t)for t in r[5][j][3:]]for r in rows]
        raw.append(picks)
        pooled=[None]*len(rows)
        for ids in by.values():
            mean=np.mean([rows[i][5][j][3:]for i in ids],axis=0)
            candidate=[rank(t)for t in mean]
            for i in ids:
                pooled[i]=candidate
                if candidate!=picks[i]:changed.append([j,i,picks[i],candidate])
        merged.append(pooled)
    def conflicts(j):
        return {i for ids in groups[j].values()if len({dec[k]for k in ids})>1 for i in ids}
    assert sorted(conflicts(0))==collision
    def summarize(ids,mode):
        ss=set(ids);results=[]
        for j,k in enumerate(STEPS):
            pools=[Counter(dec[i]for i in members if i in ss)for members in groups[j].values()]
            pools=[t for t in pools if t]
            possible=[len(pools),sum(sum(t.values())for t in pools if len(t)==1),sum(max(t.values())for t in pools)]
            if not ss:results.append(None);continue
            g=[sites[i][4][j] for i in ids]
            out=dict(k=k,upper=possible,extra=sum(t[2]for t in g),limited=sum(t[3]for t in g),
                     failed_cuts=sum(not t[1]for t in g),methods={})
            for t,name in enumerate(METHODS):
                got=defaultdict(list);split=0;contains=0
                win=[];lose=[];correct=[]
                for i in ids:
                    pick=mode[j][i][t]
                    prev=mode[0][i][t]==[dec[i]]
                    ok=pick==[dec[i]]
                    if ok:correct.append(i)
                    if ok and not prev:win.append(i)
                    if prev and not ok:lose.append(i)
                    got[sites[i][0]].append(int(ok))
                    if dec[i]in pick:contains+=1;split+=1/len(pick)
                if mode is merged:assert len(correct)<=possible[2]
                out['methods'][name]=dict(tp=len(correct),incl=contains,split=split,
                        macro=fmean(fmean(x)for x in got.values()),win=win,lose=lose)
            results.append(out)
        return dict(n=len(ids),docs=len({sites[i][0]for i in ids}),results=results)
    scopes={'collision':collision,'all':list(allids),'clear':clean,'safe':safe,
            'safe_collision':sorted(set(safe)&set(collision))}
    timeline={}
    cf=[conflicts(j) for j in range(len(STEPS))]
    for i in allids:
        def first(flags):return next((j for j,s in enumerate(flags)if s),None)
        def history(m):
            ok=[p[i][m]==[dec[i]]for p in raw]
            return [first(ok),any(a and not b for a,b in zip(ok,ok[1:]))]
        distinct=[i not in c for c in cf]
        timeline[i]=dict(distinct=distinct,first=first(distinct),history=[history(m)for m in range(3)],
           gold=dec[i],picks=[p[i]for p in raw],extent=[z[2]for z in sites[i][4]],
           bad=[j for j,z in enumerate(sites[i][4]) if not z[1]])
    out={'raw':{k:summarize(ids,raw)for k,ids in scopes.items()},'changed':changed,
         'merged':{k:summarize(ids,merged)for k,ids in scopes.items()},'timeline':timeline}
    assert all(v['n']==out['merged'][k]['n']for k,v in out['raw'].items())
    return out

def main(folder):
    paths,data,hashes=read_batch(folder)
    sites,err,cells=points(paths,data)
    return dict(hashes=hashes,max_error=err,cells=cells,steps=STEPS,methods=METHODS,**grade(data,sites))
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('make','check') and sys.argv[2] in ('1','2')
    q=main(D/('后读地址程序'+sys.argv[2]))
    f=D/'后读地址复核.json'
    blob=(json.dumps(q,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sys.argv[1]=='make':
        with f.open('xb')as stream:stream.write(blob)
    assert f.read_bytes()==blob
    print(digest(f),q['hashes'])
    print(q['max_error'],q['cells'],'changes',len(q['changed']))
    for name,t in q['raw'].items():
        print(name,t['n'],t['docs'])
        for r in t['results']:
            if r:print(r['k'],r['upper'],r['extra'],r['limited'],r['failed_cuts'],
                       [(v['tp'],v['incl'],round(v['macro'],4),len(v['win']),len(v['lose']))for v in r['methods'].values()])
    print('OK',psutil.Process().memory_info().peak_wset//2**20,'MiB')
