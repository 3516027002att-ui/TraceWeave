"""Audit the sealed window ablation with original cuts and per-branch exact tie expectations."""
from pathlib import Path
import sys,os,re,csv,json,math,psutil
from collections import defaultdict
from fractions import Fraction as F
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
from cue_verify import parse,digest
import local_job as job

D=job.D
METHODS=['words','local','grams','localgrams','static','L12']
def receipts(trial):
    folder=D/(job.name+'程序'+trial)
    logs=[folder/'run.json',folder/'output/receipt.json']
    a,b=map(parse,logs)
    assert (a['provider'],a['endpoint'],a['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert a['exit']==b['exit']==0 and not any(rec.get(k)for rec in [a,b] for k in ['aborted','issue','extra'])
    assert b['unchanged'] and b['run']==digest(logs[0])
    pins=job.verify()
    assert parse(job.pin)['hash']==pins and all(v==pins[k] for k,v in a['files'].items())
    assert a['inputs']==b['inputs']=={k:digest(p)for k,p in job.inputs().items()}
    assert b['launcher']==pins['cue_job.py'] and a['outputs']=={'cue.py':b['source']}
    scores=folder/'output/cues.json'
    assert digest(folder/'cue.py')==b['source'] and digest(scores)==b['output']
    old=D/'后读地址程序1/output/cues.json'
    choices=D/'第二名额程序1/output/cues.json'
    assert digest(old)=='75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6'
    assert digest(choices)=='1f5732782126cf87adacbc66c8a16a68175ff96c2b27675fe0e3fb3bb76496c0'
    hashes={str(p.relative_to(D)):digest(p)for p in [*logs,scores,old,choices,job.pin,folder/'cue.py',Path(__file__)]}
    return hashes,parse(scores),parse(old),parse(choices)

def features(s):
    words=[r.lower() for r in re.split('[^a-zA-Z]+',s)if r]
    trim=lambda w:(w[:-3]+'y' if w.endswith('ies') else w[:-1] if w.endswith('s') and not w.endswith('ss') else w) if len(w)>4 else w
    return {trim(w)for w in words if len(w)>=4}, {t for w in words for t in zip(w,w[1:],w[2:])}

def sim(u,v):
    if not u or not v:return 0.
    return sum(t in u for t in v)/math.sqrt(len(u)*len(v))

def tested(rows,prior,branches,marks):
    enc=Tokenizer.from_file(str(job.j.TK))
    enc.no_padding()
    enc.no_truncation()
    pack=parse(job.inputs()['pack.json'])
    assert len(rows)==len(prior)==len(branches)==len(marks)==637
    tables={d:[features(s)for s in obj['f']] for d,obj in pack.items()}
    assert sum(map(len,tables.values()))==385
    seen=set()
    checks=0
    for i,(r,orig,groups,gold)in enumerate(zip(rows,prior,branches,marks,strict=True)):
        doc,p,m,b,limit,e,*new=r
        assert r[:5]==orig[:5] and e==orig[5][3][0]==min(limit,b+16) and new[0]==orig[5][3][5]
        assert (doc,p,m)==(gold['doc'],int(gold['p']),int(gold['m'])) and int(gold['global'])==i
        seen.add((doc,p))
        src=pack[doc]['p'][p]
        st=int(gold['char_start'])
        assert src[st:st+5]=='[REF]' and src[:st].count('[REF]')==m
        text=enc.encode(src,add_special_tokens=False)
        ids=text.ids
        assert b==1+text.char_to_token(st+4)
        nxt=src.find('[REF]',st+5)
        assert limit==(text.char_to_token(nxt)if nxt>=0 else len(ids))
        full,tail=enc.decode_batch([ids[:e],ids[:e][-24:]],skip_special_tokens=False)
        assert len(new)==4
        for j,v in enumerate(new):
            u=features((full,tail)[j%2])[j//2]
            assert [sim(u,entry[j//2]) for entry in tables[doc]]==v
            checks+=len(v)
        vectors=new+orig[5][3][3:5]
        def tops(v,omit=None):
            choices=sorted((score,t)for t,score in enumerate(v)if t!=omit)
            return sorted(t for score,t in choices if score>=choices[-1][0]-1.e-8)
        assert tops(new[0])==[t[0]for t in groups]
        answers=[]
        for a,w,u,v,_ in groups:
            picks=[tops(vec,a)for vec in vectors]
            assert [picks[j]for j in (0,4,5)]==[w,u,v]
            answers.append([a,*picks])
        yield i,doc,answers,checks
    assert len(seen)==408

def avg(v):return sum(v,F(0))/len(v)
def stats(i,doc,answers,y):
    cut=[]
    for a,*methods in answers:
        cases=[tuple(int(y in (a,t))for t in m)for m in methods]
        cut.append(cases)
    probs=[avg([avg(x) for x in col])for col in zip(*cut,strict=True)]
    limits=[]
    for j in range(5):
        limits.append([min(min(x[5])-max(x[j]) for x in cut), max(max(x[5])-min(x[j])for x in cut)])
        assert limits[-1][0]<=probs[5]-probs[j]<=limits[-1][1]
    return dict(i=i,doc=doc,probs=probs,range=limits,choices=answers)

def summarize(records):
    by=defaultdict(list)
    for r in records:by[r['doc']].append(r)
    assert len(by)==33
    overall=[sum(a,F(0)) for a in zip(*(r['probs']for r in records),strict=True)]
    macro=[avg([avg([r['probs'][j]for r in ds])for ds in by.values()])for j in range(6)]
    comparisons=[]
    for j in range(5):
        delta=[r['range'][j]for r in records]
        bounds=[sum(row[k]for row in delta)for k in (0,1)]
        papers=[avg([avg([r['range'][j][k]for r in ds])for ds in by.values()])for k in (0,1)]
        comparisons.append(dict(bounds=bounds,paper=papers,win=[r['i']for r in records if r['range'][j][0]==1],
                            loss=[r['i']for r in records if r['range'][j][1]==-1]))
    wins=[r for r in records if r['range'][0][0]==1]
    definite=[r['i']for r in wins if max(r['probs'][1:4])==1]
    possible=[r['i']for r in wins if max(r['probs'][1:4])>0]
    missing=[r['i']for r in wins if max(r['probs'][1:4])==0]
    assert set(definite)<=set(possible) and len(wins)==len(possible)+len(missing)
    return dict(n=len(records),coverage=overall,macro=macro,vs=comparisons,definite=definite,possible=possible,missing=missing)

def main(trial,create):
    sig,score,base,branches=receipts(trial)
    with (D/'三套段号.tsv').open(encoding='utf8')as f:
        marks=list(csv.DictReader(f,delimiter='\t'))
    rows=[]
    for i,doc,answers,checks in tested(score,base,branches,marks):
        rows.append(stats(i,doc,answers,int(marks[i]['col'])))
    prior=parse(D/'第二名额复核.json')['results']
    result={'all':summarize(rows),'clear':summarize([r for r,m in zip(rows,marks,strict=True) if m['risk']=='0'])}
    for key,v in result.items():
        pre=prior[key]
        assert pre['n']==v['n']
        for p,q in [('coverage','count'),('macro','macro')]:
            assert [v[p][k]for k in (0,4,5)]==list(map(F,pre[q][1:4]))
        for j,tag in [(0,'T16'),(4,'static')]:
            x=pre['comp'][tag]
            assert all(v['vs'][j][k]==x[l]for k,l in [('win','wins'),('loss','losses'),('bounds','bounds')])
    rec=dict(hashes=sig,checks=checks,methods=METHODS,results=result,rows=rows)
    path=D/'局部文字复核.json'
    blob=(json.dumps(rec,ensure_ascii=False,default=str,allow_nan=False,separators=(',',':'))+'\n').encode()
    if create:
        with path.open('xb')as f:f.write(blob)
    assert path.read_bytes()==blob
    print('checks',checks,'branches',sum(map(len,branches)))
    for key,v in result.items():
        print(key, 'expected count, macro %, L12 vs comparator count range and macro pp, strict win/loss')
        for j,name in enumerate(METHODS):
            extra=[]
            if j<5:
                x=v['vs'][j]
                extra=[x['bounds'],[round(float(t)*100,4)for t in x['paper']],len(x['win']),len(x['loss'])]
            print(name,round(float(v['coverage'][j]),4),round(float(v['macro'][j])*100,4),*extra)
        print('sure, possible, still missing',len(v['definite']),len(v['possible']),v['missing'])
    for i in (44,45,147,148,149,150,265,267,318,406,407,408,409,546,547,550,551):
        print(i,marks[i]['col'],*[str(v)for v in rows[i]['probs']],rows[i]['choices'] if i in (546,547) else '')
    print('OK',digest(path),'peak MiB',psutil.Process().memory_info().peak_wset//2**20)

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1] in ('make','check') and sys.argv[2] in ('1','2')
    main(sys.argv[2],sys.argv[1]=='make')
