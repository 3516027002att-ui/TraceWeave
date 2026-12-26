"""Post-receipt audit. Verify candidate permissions separately from observed predictions.
Recreate projections from prefix-local addresses. Preserve the returned program untouched.
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import product,combinations
from collections import Counter
import sys,json
import calibrate_verify as cv
from calibrate_verify import D,dig,j,job
from tokenizers import Tokenizer

W=D/'邻句校准程序1'
P=D/'邻句三模型'
OUT=D/'邻句校准复核.json'
read=j.d.read
K=range(4)

def validate():
    run=read(W/'run.json')
    rec=read(W/'output/receipt.json')
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert not any(row.get(k) for row in (run,rec) for k in ('exit','issue','aborted','extra'))
    assert run['inputs']==rec['inputs']==job.pins()['inputs']
    assert run['files'][j.SPEC.name]==dig(j.SPEC) and run['files'][j.PLAN.name]==dig(j.PLAN)
    assert all(x['duration']<x['timeout'] and x['maximum']<x['limit']for x in (run,rec))
    assert run['minimum']>1810 and rec['minimum']>1690
    assert rec['run']==dig(W/'run.json') and rec['unchanged'] and rec['launcher']==dig(Path(j.__file__))
    assert run['outputs']=={'cue.py':rec['source']} and dig(W/'cue.py')==rec['source']=='b572d7ed8938a8e8efe6592b14a89d18fca2eef832c8dba56b38ff7ee0363121'
    assert dig(W/'output/cues.json')==rec['output']=='42ed87fe81b7af08eb9a24db29428ae5d8a55b29cefc52d211482440d078b586'
    assert dig(P/'seal.json')=='790a0649f08397b7120740fad75023a7cdee2ea33d655b78a2236ba051724b10'
    pins=read(P/'seal.json')['pins']
    assert pins['files']['同段分工复验/邻句三模型/cases.json']==dig(P/'cases.json')
    for key,value in pins['inputs'].items():assert dig(P/(key+'.input.json'))==value
    return [W/'run.json',W/'cue.py',W/'output/receipt.json',W/'output/cues.json',job.lock,job.scores,
            job.pre,Path(__file__),Path(cv.__file__),D/'邻句校准审前.md',P/'seal.json']

def observe():
    """Return full and physically observed token columns. Slot addresses are independent of IDs."""
    tok=read(job.tok)
    c=read(P/'cases.json')
    # Do not import dual_job in this process. It would replace cue_job's paths and input function.
    slots,text=tok['slots']['values'],c['texts']
    assert tok['slots']['vary']==list(range(8)) and len(text)==len(slots)==16
    assert text[0]==read(j.SOURCE/'pack.json')['w17']['p'][9]
    for x,row in zip(text,slots,strict=True):
        assert x==text[0].replace(' '.join(slots[0][:4]),' '.join(row[:4])).replace(' '.join(slots[0][4:]),' '.join(row[4:]))
    en=Tokenizer.from_file(str(j.TK))
    en.no_truncation()
    en.no_padding()
    base=[en.encode(t,add_special_tokens=False)for t in text]
    visible={}
    lengths={}
    for m in job.src:
        native=read(P/(m+'.input.json'))['cuts'] if m!='qwen' else None
        for cut,ends in c['ends'].items():
            assert ends==[t.offsets[int(cut)-1][1]for t in base]
            prefixes=[t[:b]for t,b in zip(text,ends,strict=True)]
            ids=native[cut]['ids'] if native else [en.encode(x,add_special_tokens=False).ids for x in prefixes]
            n,=set(map(len,ids))
            lengths.setdefault(m,{})[cut]=n
            # Exact phrase inclusion in the intended part of the sentence, not a position < cut test for slots.
            for pre,row in zip(prefixes,slots,strict=True):
                assert ' '.join(row[:4])in pre
                assert (' '.join(row[4:])in pre)==(int(cut)>=186)
            t=tok[m]
            cur=[k for k in t['vary'] if k<n]
            assert cur==[k for k,v in enumerate(zip(*ids,strict=True)) if len(set(v))>1]
            for fi,row in enumerate(ids):
                assert [row[k]for k in cur]==t['values'][fi][:len(cur)]
            visible[m,cut]={'ids':set(cur),'slots':set(range(8 if int(cut)>=186 else 4))}
    return tok,visible,lengths

def enumerate_groups(keys,g):
    groups={}
    for a,k in enumerate(keys):groups.setdefault(k,[]).append(a)
    return min(min(g[a][i]for a in G for i in (0,2))-max(g[a][i]for a in G for i in (1,3))for G in groups.values())

def direct(positions,columns,g):
    families={'strict':[],'robust':[]}
    for n in range(len(positions)+1):
        for subset in combinations(positions,n):
            keys=[tuple(columns[k][a]for k in subset)for a in K]
            gap=enumerate_groups(keys,g)
            for label,eps in [('strict',0),('robust',4)]:
                if gap>eps and not any(set(s)<=set(subset)for s in families[label]):
                    families[label].append(list(subset))
    return families

def recover():
    fixed=validate()
    inputs,visible,lengths=observe()
    expected,diag=cv.readall()
    returned=read(W/'output/cues.json')
    assert set(returned)==set(expected)
    raw=json.loads(job.scores.read_bytes(),parse_float=F,parse_int=F)
    domain_diff={}
    errors={}
    for key,want in expected.items():
        m,l,cut,q=key.split('/')
        index=lambda k,i:4*i+k if q=='1' else 4*k+i
        mat=raw[m][l][cut]
        offset=0 if q=='1' else 4
        # Neighbour first. Recompute the raw margins independently of fixed-point conflicts.
        g=[[sum(t*v for t,v in zip((1,-1,1,-1),mat[index(k,i)][offset:offset+4],strict=True))*500000
            for i in K]for k in K]
        assert [[float(x)for x in row] for row in zip(*g,strict=True)]==diag[key]['g']
        check={'correct':sum((-1)**i*g[k][i]>1 for i,k in product(K,repeat=2)),
               'zero':sum(abs(x)<=1 for row in g for x in row),
               'flip':[[i,a,b]for i in K for a,b in ((0,2),(1,3))if g[a][i]*g[b][i]<0 and min(abs(g[a][i]),abs(g[b][i]))>1],
               'gaps':[float(enumerate_groups(code,g))for code in ('0000','0101','0011','0110','0123')]}
        for part in ('ids','slots'):
            t=inputs[m if part=='ids' else part]
            cols={}
            for address,col in zip(t['vary'],zip(*t['values'],strict=True),strict=True):
                if len({col[index(k,0)]for k in K})==1:
                    assert all(col[index(k,i)]==col[index(0,i)]for k,i in product(K,repeat=2))
                    continue
                assert all(col[index(k,i)]==col[index(k,0)]for k,i in product(K,repeat=2))
                cols[address]=[col[index(k,0)]for k in K]
            used=sorted(k for k in cols if k<int(cut))
            legal=sorted(visible[m,cut][part]&cols.keys())
            assert legal==(sorted(cols)if int(cut)>=186 else [])
            check[part]=direct(legal,cols,g)
            if used!=legal:
                domain_diff[key+'/'+part]={'allowed':legal,'program':used}
                assert direct(used,cols,g)==returned[key][part]
        assert check==want,key
        assert set(returned[key])==set(want)
        for field,x in want.items():
            if x!=returned[key][field]:
                errors[key+'/'+field]={'program':returned[key][field],'recomputed':x}
    assert list(errors)==['smol/12/186/1/ids']
    assert len(domain_diff)==20 and set(errors)<=set(domain_diff)
    assert Counter(k.rsplit('/',1)[1] for k in domain_diff)=={'slots':16,'ids':4}
    print('64/64 direct vs pair conflicts. Receipt defects: domains',len(domain_diff),'output differences',errors)
    obj={'hashes':{p.relative_to(D).as_posix():dig(p) for p in fixed},'native_lengths':lengths,
         'program_domain_errors':domain_diff,'program_output_errors':errors,'recomputed':expected,'diagnostics':diag}
    return json.loads(json.dumps(obj,allow_nan=False))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['save'],['check'])
    result=recover()
    if sys.argv[1]=='save':j.d.write(OUT,result)
    assert read(OUT)==result
    cv.show(result['recomputed'],result['diagnostics'])
