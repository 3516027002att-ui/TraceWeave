"""Independent checks for lex. No new forward passes. Validate all scores before joining addresses."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path
import csv, json, math, re, os, sys
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
from cue_verify import parse, digest
import lex_job as job

D=job.D
METHODS=('caps_full','caps_tail','ids_full','ids_tail')
KEYS=('words','local_in','H_in','H_any')+tuple(m+'_'+s for m in METHODS for s in ('any','in'))

def load(trial):
    dest=D/(job.name+'程序'+trial)
    a,b=dest/'run.json',dest/'output/receipt.json'
    run,receipt=parse(a),parse(b)
    pins=parse(job.pin)['hash']
    assert job.verify()==pins
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert run['inputs']==receipt['inputs']=={k:digest(p)for k,p in job.inputs().items()}
    assert not any(r.get(k) for r in (run,receipt) for k in ('exit','issue','extra','aborted'))
    assert receipt['exit']==run['exit']==0 and receipt['unchanged']
    assert all(pins[k]==v for k,v in run['files'].items())
    assert receipt['launcher']==pins['cue_job.py'] and receipt['run']==digest(a)
    assert digest(dest/'cue.py')==receipt['source'] and run['outputs']=={'cue.py':receipt['source']}
    out=dest/'output/cues.json'
    assert digest(out)==receipt['output']
    # Three earlier files share one basename. Resolve every one through the separately pinned audits.
    local=parse(D/'局部文字复核.json')
    ties=parse(D/'文字并列复核.json')
    sources=[]
    for name,prior in [('局部文字',local),('文字并列',ties),('后读地址',local)]:
        p=D/(name+'程序1')/'output/cues.json'
        old={Path(k).as_posix():v for k,v in prior['hashes'].items()}
        assert digest(p)==old[p.relative_to(D).as_posix()]
        sources.append(p)
    hashes={p.relative_to(D).as_posix():digest(p)for p in [job.pin,a,b,dest/'cue.py',dest/'start.json',out,Path(__file__),*sources]}
    return hashes,parse(out),local,ties,tuple(map(parse,sources))

def feature(text,ids):
    terms=set()
    for x in re.split('[^a-zA-Z]+',text):
        if len(x) in (2,3) and x.isupper() and x!='REF':
            terms.add(x)
        elif len(x)>=4:
            v=x.lower()
            if len(x)>4:
                if v.endswith('ies'):v=v[:-3]+'y'
                elif v.endswith('s') and not v.endswith('ss'):v=v[:-1]
            terms.add(v)
    return Counter(terms),Counter(ids)

def cos(u,v):
    def norm(a):return math.sqrt(sum(t*t for t in a.values()))
    return (sum(v[k]*u[k] for k in v)/(norm(u)*norm(v))) if u and v else 0.0

def top(v,S):
    assert S
    return [i for i in sorted(S) if all(v[i]>=v[j]-1.e-8 for j in S)]

def validate(out,local,ties,sources):
    txt,old,vec=sources
    tk=Tokenizer.from_file(str(job.j.TK))
    tk.no_padding()
    tk.no_truncation()
    pack=parse(job.inputs()['pack.json'])
    assert len(pack)==33 and sum(len(obj['f'])for obj in pack.values())==385
    assert len(out)==len(txt)==len(old)==len(vec)==len(local['rows'])==len(ties['rows'])==637
    cases=[]
    n=0
    checks=0
    paras=0
    delta=0.
    for d,obj in pack.items():
        caps=[feature(s,tk.encode(s,add_special_tokens=False).ids) for s in obj['f']]
        C=set(range(len(caps)))
        for p,s in enumerate(obj['p']):
            paras+=1
            t=tk.encode(s,add_special_tokens=False)
            ids=t.ids
            marks=[r.start()for r in re.finditer(r'\[REF\]',s)]
            for m,k in enumerate(marks):
                b=t.char_to_token(k+4)+1
                limit=t.char_to_token(marks[m+1])if m+1<len(marks)else len(ids)
                e=min(b+16,limit)
                scores=out[n][6:]
                assert out[n][:6]==txt[n][:6]==[d,p,m,b,limit,e] and vec[n][:5]==out[n][:5]
                assert len(scores)==4 and b<=limit and vec[n][5][3][0]==e
                f=[feature(tk.decode(sl,skip_special_tokens=False),sl) for sl in [ids[:e],ids[:e][-24:]]]
                for j,v in enumerate(scores):
                    assert len(v)==len(caps)
                    for c,cap in enumerate(caps):
                        diff=abs(cos(f[j%2][j//2],cap[j//2])-v[c])
                        assert type(v[c]) in (int,float) and diff<1.e-12
                        delta=max(delta,diff)
                        checks+=1
                words=txt[n][6]
                H=vec[n][5][3][4]
                assert words==vec[n][5][3][5]
                branches=[]
                for a,(first,A,pairs),prev,g in zip(top(words,C),old[n],local['rows'][n]['choices'],ties['rows'][n]['gates'],strict=True):
                    R=C-{a}
                    assert a==first==prev[0] and A==top(words,R)==prev[1]
                    assert g==('off' if len(A)==1 else 'positive' if max(words[k]for k in A)>0 else 'zero')
                    assert prev[2:]==[top(v,R)for v in [*txt[n][7:],vec[n][5][3][3],H]]
                    assert pairs[0][0]==top(txt[n][7],A) and pairs[-1][0]==top(H,A)
                    choices=[A,pairs[0][0],pairs[-1][0],prev[-1]]
                    for v in scores:choices.extend([top(v,R),top(v,A)])
                    assert len(choices)==len(KEYS)
                    branches.append((a,choices))
                assert branches and len(set(ties['rows'][n]['gates']))==1
                cases.append((d,p,m,g,branches))
                n+=1
    assert n==637 and paras==408 and sum(len(c[-1])for c in cases)==976
    return cases,dict(scores=checks,max_error=delta)

def mean(xs):
    xs=list(xs)
    return sum(xs,F(0))/len(xs)

def evaluate(cases,local,ties):
    with (D/'三套段号.tsv').open(encoding='utf8')as f:
        marks=list(csv.DictReader(f,delimiter='\t'))
    obj=parse(D/'原件逐处.json')
    assert [i for i,m in enumerate(marks)if int(m['risk'])]==[477,478]
    result=[]
    for i,((d,p,m,g,branches),r) in enumerate(zip(cases,marks,strict=True)):
        assert (i,d,p,m)==(int(r['global']),r['doc'],int(r['p']),int(r['m']))
        y=int(r['col'])
        assert obj[d]['objects'][y]['id']==r['rid']
        probs={k:mean(F(1) if a==y else F(int(y in pick[j]),len(pick[j]))for a,pick in branches)
               for j,k in enumerate(KEYS)}
        before=list(map(F,local['rows'][i]['probs']))
        assert [probs[k]for k in KEYS[:3]]==[F(ties['rows'][i]['cover'][j])for j in (0,1,9)]
        assert probs['H_any']==before[-1] and probs['words']==before[0]
        blind=all(x==0 for x in before[:4])and before[-1]==1
        result.append(dict(i=i,doc=d,gate=g,prev_miss=blind,cover=probs,gold=y,choices=branches))
    assert Counter(r['gate']for r in result)=={'off':544,'zero':25,'positive':68}
    assert sum(r['prev_miss']for r in result)==19
    return result

def aggregate(rows):
    docs=defaultdict(list)
    for r in rows:docs[r['doc']].append(r)
    assert len(docs)==33
    res={}
    for k in KEYS:
        def val(r):return r['cover'][k]
        parts={g:sum((val(r)for r in rows if r['gate']==g),F(0))for g in ['off','positive','zero']}
        total=sum(val(r)for r in rows)
        assert sum(parts.values())==total
        macro=mean(mean(val(r)for r in group)for group in docs.values())
        def rescue(f):return [r['i'] for r in rows if r['prev_miss']and f(val(r))]
        res[k]=dict(total=total,macro=macro,by_gate=parts,must=rescue(lambda v:v==1),maybe=rescue(bool))
    return res

def main(mode,trial):
    hashes,out,local,ties,sources=load(trial)
    cases,checks=validate(out,local,ties,sources)
    rows=evaluate(cases,local,ties)
    stats={'all':aggregate(rows),'clear':aggregate([r for r in rows if r['i']not in (477,478)])}
    passed=[m for m in METHODS if all(x[m+'_in'][k]>=x['H_in'][k]for x in stats.values()for k in ('total','macro'))]
    rep=dict(hashes=hashes,checks=checks,methods=KEYS,stats=stats,parity=passed,rows=rows)
    blob=(json.dumps(rep,ensure_ascii=False,allow_nan=False,default=str,separators=(',',':'))+'\n').encode()
    path=D/'文字丢词复核.json'
    if mode=='create':
        with path.open('xb')as f:f.write(blob)
    assert path.read_bytes()==blob
    print(checks,'parity',passed)
    print('strategy all macro clear macro off positive zero must maybe')
    for k,a in stats['all'].items():
        b=stats['clear'][k]
        print(k,*[round(float(t),4) for t in [a['total'],a['macro']*100,b['total'],b['macro']*100,*a['by_gate'].values()]],a['must'],a['maybe'])
    for i in (205,223,364,502,503):
        r=rows[i]
        print(i,r['gold'],r['gate'],*[str(v)for v in r['cover'].values()])
    print('19',[(r['i'],[m for m in METHODS if r['cover'][m+'_any']])for r in rows if r['prev_miss']])

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1] in ('create','check') and sys.argv[2] in ('1','2')
    main(*sys.argv[1:])
