"""Independent replay of the same-token control. Does not import the submitted code."""
import os,sys,re,json,math,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from tokenizers import Tokenizer
import cue_verify as cq
from dispatch_fifty import HERE as D,digest
import swap_job as job

def words(s):
    return [w.lower() for w in re.split('[^A-Za-z]+',s) if w]
def base(w):
    if len(w)<5:return w
    if w.endswith('ies'):return w[:-3]+'y'
    if w.endswith('s') and w[-2]!='s':return w[:-1]
    return w
def vocab(seq):
    return {base(w) for w in seq if len(w)>=4}
def local(p,at):
    # Clip at punctuation, then split the interval half-way to each neighboring marker.
    scanner=re.compile(r'\[REF\]|[a-zA-Z]+')
    l=re.split('[.!?]',p[:at])[-1]
    r=re.split('[.!?]',p[at+5:])[0]
    left=[w.lower()for w in scanner.findall(l)][::-1]
    right=[w.lower()for w in scanner.findall(r)]
    def span(x,left):
        if '[ref]' not in x:return x[:12]
        d=x.index('[ref]')+1
        return x[:min(12,(d-int(left))//2)]
    return vocab(span(left,True)+span(right,False))
def votes(v,w):
    if not w:return list(v)
    return [v[i]+1/(12+sum(x>=a-1e-8 for x in w)) for i,a in enumerate(w)]
def top(a):
    if a is None:return []
    return np.flatnonzero(np.array(a)>=max(a)-1e-8).tolist()
def validate(root):
    assert cq.parse(D/'同词换位读前.json')['hash']==job.verify()
    paths=job.inputs()
    run=cq.parse(root/'run.json')
    receipt=cq.parse(root/'output'/'receipt.json')
    assert digest(root/'cue.py')==receipt['source']==run['outputs']['cue.py']
    assert digest(root/'run.json')==receipt['run'] and receipt['output']==digest(root/'output'/'cues.json')
    assert receipt['unchanged'] and not receipt['extra'] and not receipt['exit'] and not receipt.get('aborted')
    assert {k:digest(p)for k,p in paths.items()}==receipt['inputs']==run['inputs']
    pack=cq.parse(paths['pack.json'])
    old=cq.parse(paths['old.json'])
    new=cq.parse(root/'output'/'cues.json')
    enc=Tokenizer.from_file(str(paths['tokenizer.json']))
    enc.no_truncation()
    enc.no_padding()
    assert len(old)==len(new)==637
    diff=defaultdict(float)
    ix=0
    with np.load(paths['combined.npz'],allow_pickle=False)as archive:
        for doc,parts in pack.items():
            caps=[vocab(words(s))for s in parts['f']]
            df=Counter(w for t in caps for w in t)
            def lex(x):
                u=[math.fsum(1/df[w]for w in c&x)for c in caps]
                return u if any(u)else None
            matrices={k:archive[doc+'_'+w+'_T'] for k,w in zip('TLC','blc')}
            d=0
            for i,p in enumerate(parts['p']):
                encoded=enc.encode(p,add_special_tokens=False)
                for m,t in enumerate(re.finditer(r'\[REF\]',p)):
                    a,b=old[ix],new[ix]
                    assert [a[k]for k in ('doc','p','m','at')]==[doc,i,m,t.start()]
                    assert set(b)=={'doc','p','m','ids','forms','past','scores'}
                    assert [b[k]for k in ('doc','p','m')]==[doc,i,m]
                    ids=[]; past=set()
                    if a['cue']:
                        word,lo,hi,_,_=a['cue']
                        assert p[lo:hi].lower()==word
                        span=[j for j,(x,y) in enumerate(encoded.offsets) if max(lo,x)<min(hi,y)]
                        assert span==a['tok'] and span
                        ids=[encoded.ids[j]for j in span]
                        past=vocab(words(p[:hi])[-24:])
                    near=local(p,t.start())
                    assert ids==b['ids'] and sorted(past)==b['past'] and sorted(near)==b['forms'],(ix,past,near,b['forms'])
                    scores={k:v[d].tolist() for k,v in matrices.items()}
                    scores.update(forms=lex(near),past=lex(past))
                    for s in ('0','12'):
                        scores['T'+s]=votes(scores['T'],a['scores']['h'+s])
                    assert set(scores)==set(b['scores'])
                    for k,v in scores.items():
                        diff[k]=max(diff[k],cq.check_vec(v,b['scores'][k],(ix,k)))
                    ix+=1;d+=1
            assert all(v.shape==(d,len(caps)) for v in matrices.values())
    assert ix==637
    return new,old,dict(diff)
def analyze(root):
    new,old,diff=validate(root)
    data=cq.parse(D/'自动选词复核.json')['rows']
    keys=cq.parse(D/'answers.json')
    assert digest(D/'answers.json')==cq.parse(D/'材料封存.json')['files']['answers.json']
    groups=defaultdict(list); local_index=Counter()
    scored=[]; methods=['h0','h12','order','multi','forms','past','T','L','C','T0','T12']
    for i,(a,b,r)in enumerate(zip(old,new,data,strict=True)):
        doc=r['doc']; target=keys[doc]['slots'][local_index[doc]]
        local_index[doc]+=1
        assert r['gold']==target['j'] and r['risk']==target['risk']
        assert r['cue']==a['cue'] and all(a[k]==r[k]for k in ('doc','p','m','at'))
        if b['ids']:groups[(doc,r['cue'][0],tuple(b['ids']))].append(i)
        values=a['scores']|b['scores']
        choices={k:top(values[k])for k in methods}
        state={k:cq.mark(v,r['gold'])for k,v in choices.items()}
        assert all(state[k]==r['state'][k] for k in ('h0','h12','multi','order'))
        scored.append(dict(i=i,doc=doc,p=r['p'],m=r['m'],g=r['gold'],kind=target['kind'],
                       state=state,choices=choices,values=values))
    def hit(i,m):return scored[i]['state'][m]=='hit'
    def compare(i,j,m):
        x,y=(scored[u]['values'][m] for u in (i,j))
        # A missing vector gives no preference, and is an abstention for top-1.
        a,b=scored[i]['g'],scored[j]['g']
        val=(0 if not x else x[a]-x[b])-(0 if not y else y[a]-y[b])
        return 1 if val>1e-8 else -1 if val < -1e-8 else 0
    pairs=[]; same=[]; used=set()
    for (doc,word,ids),seq in groups.items():
        for i,j in combinations(seq,2):
            a,b=data[i],data[j]
            assert old[i]['scores']['h0']==old[j]['scores']['h0']
            if a['gold']==b['gold']:
                same.append([i,j]);continue
            sign={k:compare(i,j,k) for k in methods}
            assert sign['h0']==sign['order']==0
            flags=['all']
            if not (a['risk']or b['risk']):
                flags.append('primary')
                flags.append('across' if a['p']!=b['p'] else 'within')
                if a['side']==b['side']=='left':flags.append('before')
                if not (a['incl'] or b['incl']):flags.append('absent')
                if scored[i]['kind']==scored[j]['kind']:flags.append('type')
                if (doc,word,ids) not in used:flags.append('first')
                used.add((doc,word,ids))
            pairs.append(dict(doc=doc,i=i,j=j,word=word,ids=list(ids),flags=flags,sign=sign))
    tables={}
    for s in ['all','primary','across','within','before','absent','type','first']:
        part=[v for v in pairs if s in v['flags']]
        stats={}
        for m in methods:
            by=defaultdict(list)
            for v in part:by[v['doc']].append(v['sign'][m])
            c=Counter(v['sign'][m]for v in part)
            stats[m]=dict(sign=[c[k]for k in (1,0,-1)],docs=len(by),
                          macro=sum((1+sum(v)/len(v))/2 for v in by.values())/len(by)if by else None,
                          both=sum(hit(v['i'],m)and hit(v['j'],m)for v in part),
                          neither_pos=sum(v['sign'][m]>0 and not hit(v['i'],m)and not hit(v['j'],m)for v in part))
        tables[s]=dict(n=len(part),stats=stats)
    special=[i for i,r in enumerate(data) if hit(i,'h12') and not r['incl']]
    assert len(special)==23
    common={m:[i for i in special if hit(i,m)]for m in methods}
    comp={}
    for m,n in [('T12','T'),('T12','T0'),('T0','T'),('h12','T'),('h12','forms')]:
        comp[m+'-'+n]=cq.compare(scored,m,n)
    for r in scored:del r['values']
    return dict(meta={k.name:digest(k)for k in [root/'run.json',root/'cue.py',root/'output'/'receipt.json',
          root/'output'/'cues.json',D/'同词换位读前.json',D/'自动选词复核.json',Path(__file__),D/'cue_verify.py']},
          maximum=diff,groups=len(groups),repeat_groups=sum(len(v)>1 for v in groups.values()),
          stable=same,tables=tables,overlap=common,full=cq.table(scored),comparisons=comp,pairs=pairs,rows=scored)
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('make','check') and sys.argv[2]in ('1','2')
    path=D/'同词换位复核.json'
    out=analyze(D/('同词换位程序'+sys.argv[2]))
    raw=(json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sys.argv[1]=='make':
        with path.open('xb')as f:f.write(raw)
    assert raw==path.read_bytes()
    print(out['maximum'],out['groups'],out['repeat_groups'],len(out['stable']))
    for k,d in out['tables'].items():
        print(k,d['n'],d['stats']['T']['docs'],{m:v['sign']for m,v in d['stats'].items()if m in ['T','h12','forms','T12']})
    print('637', {k:v['counts'][0]for k,v in out['full'].items()})
    print('23', {k:len(v) for k,v in out['overlap'].items()})
    print('OK',cq.psutil.Process().memory_info().peak_wset//2**20,'MiB')
