"""Replay against publisher XML, then evaluate fixed proposals. No trained reader or new scoring."""
import json,sys,csv,io,contextlib
from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
from cue_verify import D,digest,parse,psutil
import source_positions as sp
import panel_job as job

METHODS='h0 h12 text24 textAll para order token'.split()
def read_batch(folder):
    checks=job.verify()
    seal=D/'分图核对读前.json'
    assert parse(seal)['hash']==checks
    run=parse(folder/'run.json')
    receipt=parse(folder/'output/receipt.json')
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    for r in (run,receipt):
        assert r['exit']==0 and not r.get('aborted') and not r.get('issue') and not r['extra']
    assert receipt['unchanged'] and receipt['run']==digest(folder/'run.json')
    assert receipt['inputs']==run['inputs']=={k:digest(p) for k,p in job.inputs().items()}
    assert receipt['source']==run['outputs']['cue.py']==digest(folder/'cue.py')
    assert receipt['output']==digest(folder/'output/cues.json')
    assert all(v==checks[k] for k,v in run['files'].items())
    return parse(folder/'output/cues.json'),{p.name:digest(p)for p in [Path(__file__),folder/'cue.py',folder/'run.json',
                folder/'output/receipt.json',folder/'output/cues.json',seal]}

def extract(s):
    # Scan from each alphabetic character back to the immediately preceding digit run.
    out=[]
    for offset,c in enumerate(s):
        if not (c.isascii() and c.isalpha()):continue
        k=offset
        if k and s[k-1]=='(' and s[k+1:k+2]==')':k-=1
        end=k
        while k and s[k-1].isdecimal():k-=1
        if k<end:out.append([int(s[k:end]),c.upper(),offset])
    return out

def expand(nodes,edges):
    # Distinct frozensets of members, used for reachability without consulting gold.
    parts={i:{i}for i in nodes}
    for i,j in sorted(edges):
        if parts[i] is not parts[j]:
            both=parts[i]|parts[j]
            for t in both:parts[t]=both
    return parts

def scope(rows,sets,sim,key):
    groups=defaultdict(list)
    for i,v in enumerate(rows):
        if key!='all' and v['risk']=='1':continue
        ids,_,ok=sim[i][0]
        if key=='same' and not ok:continue
        groups[v['doc'],v['rid'],tuple(ids) if key=='same' else None].append(i)
    states={}
    for g in groups.values():
        for i,j in combinations(g,2):
            if rows[i]['p']==rows[j]['p']:continue
            a,b=sets[i],sets[j]
            states[i,j]=0 if not a or not b else 1 if a==b else 2 if a&b else 3
    overlap={e for e,v in states.items()if v in (1,2)}
    parts=expand(range(len(rows)),overlap)
    extra=sorted([i,j]for (i,j),v in states.items()if v==3 and j in parts[i])
    neighbors=defaultdict(set)
    for i,j in overlap:
        neighbors[i].add(j)
        neighbors[j].add(i)
    forks=[];tri=[];bad_stars=[]
    for b,group in neighbors.items():
        if not sets[b].intersection(*(sets[x]for x in group)):
            bad_stars.append([b,sorted(group)])
        for i,j in combinations(sorted(group),2):
            if (i,j)not in states:continue
            if states[i,j]==3:forks.append([i,b,j])
            elif b<i and not sets[b]&sets[i]&sets[j]:tri.append([b,i,j])
    return dict(edges=[[i,j,v] for (i,j),v in sorted(states.items())],
                forks=sorted(forks),triangles=sorted(tri),extra=extra),sorted(bad_stars)

def compare(states):
    reuse=parse(D/'允许复用复核.json')['clear']
    old=parse(D/'同源配对复核.json')['clear']
    assert {tuple(v['pair']) for v in old['details']}==set(states)
    folder=D/'允许复用程序1/output'
    assert digest(folder/'cues.json')=='b154d3c07714b277ba81fe80efd15c0b337d7cfbb7d708dddda11f613354d930'
    ranks={(i,j):r for chunk in parse(folder/'cues.json')['clear']['edges']for i,j,r in chunk}
    assert len(ranks)==reuse['possible'] and states.keys()<=ranks.keys()
    def count(pairset):
        return [[list(e) for e in sorted(pairset) if states.get(e)==t] for t in range(4)]
    stats={}
    for t,name in enumerate(METHODS):
        q=old['methods'][name]
        mutual=set(map(tuple,q['picks']))
        assert mutual=={e for e,r in ranks.items() if max(r[t][:2])==1}
        result={'mutual':count(mutual),'unique':count(set(map(tuple,q['unique_good'])))}
        assert sum(map(len,result['mutual']))==q['totals']['true']
        for which,flag in [('single',1),('double',2)]:
            edges={e for e,r in ranks.items()if r[t][2]&flag}
            parts=expand(range(637),edges)
            closed={(a,b)for a,b in ranks if b in parts[a]}
            for cat,pairs in [('direct',edges),('closed',closed)]:
                detail=reuse['methods'][name][which][cat]
                totals=count(pairs)
                assert len(pairs)==detail['n'] and sum(map(len,totals))==detail['tp']
                result[which+'_'+cat]=totals
        stats[name]=result
    return stats

def compute(folder):
    data,hashes=read_batch(folder)
    with contextlib.redirect_stdout(io.StringIO()):
        raw=sp.main()
    assert raw==(D/'三套段号.tsv').read_bytes()
    rows=list(csv.DictReader(io.StringIO(raw.decode()),delimiter='\t'))
    assert [int(v['global'])for v in rows]==list(range(637))
    sites=[extract(v['label'])for v in rows]
    assert set(data)=={'sites','all','clear','same'} and data['sites']==sites
    for v,ts in zip(rows,sites,strict=True):
        for num,c,k in ts:
            assert type(num)is int and num==int(v['rid'].rsplit('.',1)[1][1:]) and v['label'][k].upper()==c
    sim=parse(job.inputs()['sims.json'])['sites']
    sets=[set(x[1] for x in site)for site in sites]
    out=dict(hashes=hashes,named=[i for i,v in enumerate(sets)if v],multi=[i for i,v in enumerate(sets)if len(v)>1])
    for key in ('all','clear','same'):
        expected,bad=scope(rows,sets,sim,key)
        assert json.dumps(data[key],sort_keys=True)==json.dumps(expected,sort_keys=True),key
        states={(i,j):c for i,j,c in expected['edges']}
        counts=[list(states.values()).count(t)for t in range(4)]
        out[key]=dict(counts=counts,docs=sorted({rows[i]['doc']for (i,j),v in states.items()if v}),
             bad_stars=bad,**{k:v for k,v in expected.items()if k!='edges'})
    out['methods']=compare(states)
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('make','check') and sys.argv[2] in ('1','2')
    data=compute(D/('分图核对程序'+sys.argv[2]))
    blob=(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    file=D/'分图核对复核.json'
    if sys.argv[1]=='make':
        with file.open('xb')as f:f.write(blob)
    assert file.read_bytes()==blob
    print(digest(file),data['hashes'])
    print('named',len(data['named']),'multi',data['multi'])
    for k in ('all','clear','same'):print(k,data[k])
    for name,rows in data['methods'].items():
        print(name, {k:[len(g)for g in row]for k,row in rows.items()})
    print('OK',psutil.Process().memory_info().peak_wset//2**20,'MiB')
