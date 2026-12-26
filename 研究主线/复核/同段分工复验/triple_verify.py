"""Independent input, vectors, pairs, and scoring for 三处同源前. No new forward pass."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations,groupby
from statistics import fmean
import math,re,os,sys,json
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[name]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from tokenizers import Tokenizer
from cue_verify import parse,psutil
import triple_job as runner
from dispatch_fifty import digest,HERE as D
EPS=1e-8
METHODS='h0 h12 text24 textAll para order token'.split()
TYPES=['aab','aba','abb']

def stems(text):
    pieces=[s.lower()for s in re.split('[^a-zA-Z]+',text)]
    pieces=[v for v in pieces if v]
    def mapword(x):
        if len(x)>4:
            if x[-3:]=='ies':return x[:-3]+'y'
            if x[-1]=='s' and x[-2]!='s':return x[:-1]
        return x
    return tuple({mapword(x)for x in ls if len(x)>3}for ls in (pieces[-24:],pieces))

def check_run(folder):
    assert parse(D/'三处同源读前.json')['hash']==runner.verify()
    files=runner.inputs()
    run=parse(folder/'run.json')
    receipt=parse(folder/'output/receipt.json')
    assert run['endpoint']=='https://opencode.ai/inference/go/v1' and run['model']=='deepseek-v4.1-flash'
    assert not run['exit'] and not run.get('aborted') and not run['extra'] and not run.get('issue')
    assert receipt['source']==run['outputs']['cue.py']==digest(folder/'cue.py')
    assert digest(folder/'run.json')==receipt['run']
    assert receipt['inputs']==run['inputs']=={k:digest(v)for k,v in files.items()}
    assert receipt['unchanged'] and not receipt['exit'] and not receipt['extra'] and not receipt.get('aborted')
    assert receipt['output']==digest(folder/'output/cues.json')
    return files,parse(folder/'output/cues.json')

def read_points(paths,got):
    assert set(got)=={'sites','pairs'}
    old=parse(paths['old.json'])
    pack=parse(paths['pack.json'])
    off=parse(paths['tap.json'])['offsets']
    enc=Tokenizer.from_file(str(paths['tokenizer.json']))
    enc.no_padding()
    enc.no_truncation()
    n=0
    specs=[]
    refs=[]
    for doc,g in pack.items():
        for pi,p in enumerate(g['p']):
            tok=enc.encode(p,add_special_tokens=False)
            assert len(tok.ids)==off[n+1]-off[n]
            for mi,m in enumerate(re.finditer(re.escape('[REF]'),p)):
                item=old[len(specs)]
                assert tuple(item[k]for k in ['doc','p','m','at'])==(doc,pi,mi,m.start())
                def site(lo,hi,ids=None):
                    idx=[j for j,(a,b)in enumerate(tok.offsets)if max(a,lo)<min(b,hi)]
                    assert idx and (ids is None or idx==ids)
                    pref=enc.encode(p[:hi],add_special_tokens=False).ids
                    desc=[[tok.ids[k]for k in idx],idx[-1],tok.ids[:idx[-1]+1]==pref]
                    return desc,[off[n]+j for j in idx],stems(p[:hi])
                pair=[site(*m.span()),None]
                if item['cue']:
                    word,a,b,*_=item['cue']
                    assert p[a:b].lower()==word
                    pair[1]=site(a,b,item['tok'])
                specs.append([v and v[0] for v in pair])
                refs.append(pair)
            n+=1
        n+=len(g['f'])
    assert len(off)==n+1==794 and len(specs)==len(old)==637 and specs==got['sites']
    arrays=[]
    for k in ('qwen-h0.bin','qwen-h12.bin'):
        X=np.zeros((2,len(old),1024))
        with paths[k].open('rb')as f:
            for i,pts in enumerate(refs):
                for j,t in enumerate(pts):
                    if t is None:continue
                    for idx in t[1]:
                        f.seek(4096*idx)
                        X[j,i]+=np.frombuffer(f.read(4096),dtype='<f4')
                    norm=np.linalg.norm(X[j,i])
                    assert norm>1e-12*len(t[1])
                    X[j,i]/=norm
        assert np.isfinite(X).all()
        arrays.append(X)
    answer={}
    worst=0
    expect=iter(got['pairs'])
    for doc,group in groupby(range(len(old)),key=lambda i:old[i]['doc']):
        for i,j in combinations(group,2):
            eligible=[bool(a and b and a[0]==b[0] and (t==0 or old[i]['cue'][0]==old[j]['cue'][0]))
                      for t,(a,b)in enumerate(zip(specs[i],specs[j]))]
            if not any(eligible):continue
            ii,jj,*both=next(expect)
            assert (ii,jj)==(i,j) and len(both)==2
            for t in range(2):
                v=both[t]
                if not eligible[t]:
                    assert v is None
                    continue
                target=[float(np.dot(A[t,i],A[t,j]))for A in arrays]
                for s,u in zip(refs[i][t][2],refs[j][t][2]):
                    target.append(sum(w in u for w in s)/math.sqrt(len(s)*len(u))if s and u else 0.)
                assert all(type(x)in (int,float)and math.isfinite(x)for x in v)
                worst=max(worst,max(abs(x-y)for x,y in zip(target,v,strict=True)))
                assert np.array_equal(arrays[0][t,i],arrays[0][t,j])
                pos=[-abs(old[i]['p']-old[j]['p']),i-j,-abs(specs[i][t][1]-specs[j][t][1])]
                answer[t,i,j]=(v+pos,target+pos)
    assert next(expect,None)is None and worst<1e-12
    return specs,old,answer,worst

def grade(scores,truth):
    best=max(scores)
    ties=[z for z,x in enumerate(scores)if x>=best-EPS]
    return (sum(1<<z for z in ties), int(ties==[truth]),(1./len(ties)if truth in ties else 0.))

def score_rows(sites,old,answer):
    source=parse(D/'材料封存.json')['files']
    for n in ('answers.json','地址.json'):assert source[n]==digest(D/n)
    keys=parse(D/'answers.json')
    address=parse(D/'地址.json')
    saved=parse(D/'自动选词复核.json')['rows']
    pos=Counter()
    gold=[]
    for i,s in enumerate(old):
        d=s['doc']
        k=keys[d]['slots'][pos[d]]
        pos[d]+=1
        assert saved[i]['object']==address[d]['ids'][k['j']]
        assert saved[i]['p']==s['p']==k['p'] and saved[i]['risk']==k['risk']
        gold.append(k)
    assert all(pos[d]==len(v['slots']) for d,v in keys.items())
    records=[]
    filters=defaultdict(Counter)
    for doc,group in groupby(range(len(old)),key=lambda i:old[i]['doc']):
        for trip in combinations(group,3):
            if any(gold[i]['risk'] for i in trip):continue
            labels=[gold[i]['j']for i in trip]
            if len(set(labels))!=2:continue
            inds=list(combinations(trip,2))
            truth=next(k for k,(i,j)in enumerate(inds) if gold[i]['j']==gold[j]['j'])
            same=len(set(gold[i]['kind']for i in trip))==1
            across=len(set(old[i]['p']for i in trip))==3
            for t,reader in enumerate(('mark','cue')):
                buckets=[reader]+([reader+'3']if across else [])
                for b in buckets:filters[b]['possible']+=1
                if not all((t,i,j)in answer for i,j in inds):continue
                for b in buckets:filters[b]['same_ids']+=1
                if not all(sites[i][t][2]for i in trip):continue
                for b in buckets:filters[b]['cut_ok']+=1
                vals=[[answer[t,i,j][v]for i,j in inds] for v in (0,1)]
                grade_list=[[grade(scores,truth) for scores in zip(*table,strict=True)] for table in vals]
                assert grade_list[0]==grade_list[1] and grade_list[0][0][0]==7
                records.append(dict(d=doc,ids=trip,cols=labels,reader=reader,across=across,
                                    same_type=same,shape=TYPES[truth],best=[v[0]for v in grade_list[0]]))
    assert filters['mark']['possible']==11006 and filters['mark3']['possible']==7376
    assert filters['cue']['same_ids']==31 and filters['cue3']['same_ids']==14
    return records,dict(filters)

def stats(rows):
    data=defaultdict(lambda:defaultdict(list))
    for r in rows:data[r['d']][r['shape']].append(r)
    balanced=[d for d,a in data.items() if len(a)==3]
    def summary(m):
        def count(a):
            n=Counter()
            for r in a:
                b=r['best'][m]
                ok=b&(1<<TYPES.index(r['shape']))
                n['strict'if ok and b.bit_count()==1 else 'wrong' if b.bit_count()==1 else
                      'included'if ok else 'excluded']+=1
                n['split']+=(1/b.bit_count() if ok else 0.)
            total=len(a)
            return [n[k]for k in ('strict','wrong','included','excluded')]+[n['split']/total,n['strict']/total]
        counts=count(rows)
        by={d:count([r for l in a.values()for r in l])for d,a in data.items()}
        def avg(values):return fmean(values)if values else None
        types={k:[avg([count(data[d][k])[pos] for d in balanced])for pos in (5,4)]for k in TYPES}
        shape=[avg([v[l]for v in types.values()])if balanced else None for l in (0,1)]
        vs=Counter()
        for r in rows:
            winner=1<<TYPES.index(r['shape'])
            vs[str((r['best'][1]==winner,r['best'][m]==winner))]+=1
        return dict(counts=counts,macro=[avg([v[t]for v in by.values()])for t in (5,4)],
                    balanced=shape,types=types,h12_vs_method=dict(vs),per_doc=by)
    if not rows:return dict(n=0)
    return dict(n=len(rows),docs=len(data),shapes=dict(Counter(r['shape']for r in rows)),
                balanced_docs=balanced,methods={name:summary(i)for i,name in enumerate(METHODS)})

def main(index):
    folder=D/('三处同源程序'+index)
    files,received=check_run(folder)
    sites,old,pairs,err=read_points(files,received)
    rec,filters=score_rows(sites,old,pairs)
    tables={}
    for key in ('mark','cue'):
        subset=[r for r in rec if r['reader']==key]
        tri=[r for r in subset if r['across']]
        tables[key]=stats(subset)
        tables[key+'3']=stats(tri)
        tables[key+'3type']=stats([r for r in tri if r['same_type']])
        for shape in TYPES:tables[key+'3'+shape]=stats([r for r in tri if r['shape']==shape])
    return dict(hashes={p.name:digest(p)for p in [folder/'run.json',folder/'cue.py',folder/'output/receipt.json',
                folder/'output/cues.json',D/'三处同源读前.json',Path(__file__),D/'材料封存.json']},
                unique_sites=[sum(bool(x[t])for x in sites)for t in (0,1)],
                bad_sites=[[i for i,x in enumerate(sites)if x[t] and not x[t][2]]for t in (0,1)],
                comparisons=[sum(k[0]==v for k in pairs)for v in (0,1)],
                worst=err,filters=filters,methods=METHODS,tables=tables,trials=rec)

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1] in ('make','check') and sys.argv[2] in ('1','2')
    d=main(sys.argv[2])
    out=D/'三处同源复核.json'
    data=(json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()
    if sys.argv[1]=='make':
        with out.open('xb') as file:file.write(data)
    assert data==out.read_bytes()
    print(d['unique_sites'],[len(x)for x in d['bad_sites']],d['comparisons'],d['worst'],d['filters'])
    for k,a in d['tables'].items():
        print(k,a['n'],a.get('docs'),len(a.get('balanced_docs',[])))
        for name,q in a.get('methods',{}).items():
            if k in ('cue3','mark3','mark3aba') or name=='h12':
                print(name,q['counts'][:4], [round(x,5) if x is not None else None for x in q['macro']+q['balanced']])
    print('OK',psutil.Process().memory_info().peak_wset//2**20,'MiB')
