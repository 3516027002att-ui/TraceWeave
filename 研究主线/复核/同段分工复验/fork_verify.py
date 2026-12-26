"""Compute action conflicts only after independently checking all partitions."""
import os,sys,csv,json
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
import fork_job as j
from cue_verify import digest,parse
D=j.D
def load(trial):
    folder=D/(j.name+'程序'+trial)
    pins=j.verify()
    assert parse(j.pin)['hash']==pins
    a,b=folder/'run.json',folder/'output/receipt.json'
    r,t=parse(a),parse(b)
    assert (r['provider'],r['endpoint'],r['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    for item in (r,t):assert not item['exit'] and not item.get('issue') and not item.get('aborted') and not item['extra']
    assert t['unchanged'] and t['run']==digest(a)
    assert all(pins[x]==v for x,v in r['files'].items())
    assert r['inputs']==t['inputs']=={n:digest(p)for n,p in j.inputs().items()}
    assert r['outputs']=={'cue.py':digest(folder/'cue.py')} and t['source']==r['outputs']['cue.py']
    path=folder/'output/cues.json'
    assert digest(path)==t['output']
    return parse(path),{p.name:digest(p)for p in [Path(__file__),j.pin,a,b,folder/'cue.py',path]}

def partitions(trial):
    got,h=load(trial)
    files=j.inputs()
    enc=Tokenizer.from_file(str(files['tokenizer.json']))
    enc.no_padding()
    enc.no_truncation()
    pack=parse(files['pack.json'])
    raw=parse(D/'后读地址程序1/output/cues.json')
    assert len(raw)==637 and len(got)==6
    material=[]
    for d,p,m,b,end,scores in raw:
        s=pack[d]['p'][p]
        reads={}
        for e,cut,ok,*columns in scores[:4]:
            v=tuple(enc.encode(s[:cut],add_special_tokens=False).ids)
            assert ok and e==len(v)
            tops=tuple(tuple(c for c,x in enumerate(col) if max(col)-x<=1e-8)for col in columns)
            assert reads.setdefault(e,(v,tops))==(v,tops)
        xs=sorted(reads)
        assert xs==sorted({min(b+k,end)for k in (0,1,4,16)})
        material.append((d,xs,reads))
    tables=[]
    for incoming,(method,k) in zip(got,product(range(3),(2,3)),strict=True):
        assert len(incoming)==637
        groups=[defaultdict(list)for i in range(5)]
        outcomes={}
        for i,(d,xs,reads)in enumerate(material):
            vs=tuple(reads[e][1][method] for e in xs)
            run=0
            for r,top in enumerate(vs):
                if len(top)!=1:run=0
                elif not r or vs[r-1]!=top:run=1
                else:run+=1
                if run==k:break
            if r==len(vs)-1:
                assert incoming[i] is None
                continue
            key=(d,vs[:r+1],tuple(xs[:r+1]),reads[xs[r]][0],reads[xs[-1]][0])
            for l,g in enumerate(groups):g[key[:l+1]].append(i)
            outcomes[i]=(vs[r],vs[-1])
        assert all(set(outcomes)=={i for ids in g.values()for i in ids} for g in groups)
        for l,g in enumerate(groups):
            for ids in g.values():
                for i in ids:
                    assert len(incoming[i])==5 and type(incoming[i][l]) is int and incoming[i][l]==min(ids)
        tables.append((method,k,groups,outcomes))
    return tables,h

def audit(trial):
    tables,h=partitions(trial)
    # Pinned evidence and labels only used here, after the six tables have been checked.
    with (D/'三套段号.tsv').open(encoding='utf8') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==637
    prior=parse(D/'连续首选复核.json')['metrics']
    result={}
    for m,k,groups,outcomes in tables:
        method=['h0','h12','words'][m]
        for scope in ('all','clear'):
            sel={i for i in outcomes if scope=='all' or rows[i]['risk']=='0'}
            y={i:(int(rows[i]['col']),)for i in sel}
            plus={i for i in sel if outcomes[i][0]==y[i]!=outcomes[i][1]}
            minus={i for i in sel if outcomes[i][0]!=y[i]==outcomes[i][1]}
            base=prior[scope][method][0]['tp']
            ref=prior[scope][method][k-1]
            assert sel==set(ref['sets']['early'])
            assert plus==set(ref['sets']['win']) and minus==set(ref['sets']['lost'])
            modes=[]
            for level,g in enumerate(groups):
                bins=[sorted(set(a)&sel) for a in g.values() if sel.intersection(a)]
                others=[]
                lower=0
                per_doc=Counter()
                case=0
                for ids in bins:
                    left,right=sorted(plus.intersection(ids)),sorted(minus.intersection(ids))
                    case+=max(0,len(left)-len(right))
                    if left and right:
                        others.append([ids,left,right])
                        lower+=min(len(left),len(right))
                        per_doc[rows[ids[0]]['doc']]+=1
                assert base+case==base+len(plus)-lower
                assert not level or lower<=modes[-1]['loss']
                modes.append(dict(groups=len(bins),touched=sum(len(a[0])for a in others),
                    papers=len(per_doc),opposed=len(others),loss=lower,upper=base+case,examples=others))
            result[f'{scope}.{method}.{k}']=dict(total=len(sel),win=len(plus),lost=len(minus),
                best=base+len(plus),modes=modes)
    return dict(hashes=h,results=result)

if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('make','check')and sys.argv[2]in ('1','2')
    out=audit(sys.argv[2])
    path=D/'停读分歧复核.json'
    blob=(json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    if sys.argv[1]=='make':
        with path.open('xb')as f:f.write(blob)
    assert path.read_bytes()==blob
    print('scope/method/k n win lost best then groups/opposed/touched/papers/loss/upper')
    for key,r in out['results'].items():
        print(key,r['total'],r['win'],r['lost'],r['best'],*['/'.join(str(v[k])for k in
            ('groups','opposed','touched','papers','loss','upper')) for v in r['modes']])
    print('OK',digest(path))
