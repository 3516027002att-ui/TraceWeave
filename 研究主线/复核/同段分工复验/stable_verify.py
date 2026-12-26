"""Replay each online stopping decision against prior frozen choices, then unblind XML labels."""
import csv,json,sys
from pathlib import Path
from collections import defaultdict
from itertools import groupby
from statistics import fmean
import stable_job as job
from cue_verify import digest,parse
D=job.D
METHODS=['h0','h12','words']

def load(k):
    assert job.verify()==parse(job.pin)['hash']
    src=D/(job.name+'程序'+k)
    a,b=src/'run.json',src/'output/receipt.json'
    r,t=parse(a),parse(b)
    assert (r['provider'],r['endpoint'],r['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    for record in (r,t):
        assert not record['exit'] and not record.get('aborted') and not record['extra'] and not record.get('issue')
    assert t['unchanged'] and t['run']==digest(a)
    assert all(job.verify()[x]==v for x,v in r['files'].items())
    assert r['inputs']==t['inputs']=={n:digest(p)for n,p in job.inputs().items()}
    assert r['outputs']=={'cue.py':digest(src/'cue.py')} and t['source']==r['outputs']['cue.py']
    out=src/'output/cues.json'
    assert digest(out)==t['output']
    return parse(out),{p.name:digest(p)for p in [Path(__file__),job.pin,a,b,src/'cue.py',out]}

def stop(seq,k):
    offset=0
    for top,group in groupby(seq):
        n=len(list(group))
        if len(top)==1 and n>=k:return offset+k-1
        offset+=n
    return len(seq)-1

def audit(k):
    got,h=load(k)
    scores=parse(job.inputs()['scores.json'])
    old=parse(D/'后读地址复核.json')['timeline']
    assert len(scores)==len(old)==len(got)==637
    data=[]
    for i,((doc,p,m,b,end,reads),(cuts,records)) in enumerate(zip(scores,got,strict=True)):
        agreed=old[str(i)]
        # distinct refers to collisions ACROSS sites. Merge duplicate offsets WITHIN a site.
        extent=agreed['extent'][:4]
        points=[j for j,e in enumerate(extent) if not j or e>extent[j-1]]
        assert cuts==[b+agreed['extent'][j] for j in points]==sorted({min(b+j,end)for j in (0,1,4,16)})
        assert len(records)==3
        nc=len(reads[0][3])
        for l,(tops,r2,r3) in enumerate(records):
            assert tops==[agreed['picks'][j][l]for j in points]
            for k,r in ((2,r2),(3,r3)):
                s=stop(tops,k)
                future=set(tuple(x) for x in tops[s:])
                assert type(r[0]) is int and r[0]==s
                assert r[1] is (len(future)>1) and r[2] is (tops[s]!=tops[-1])
                assert all(stop(tops[:j+1],k)==min(j,s)for j in range(len(tops)))
        data.append((doc,p,m,cuts,records,nc))
    with (D/'三套段号.tsv').open(encoding='utf8')as f:marks=list(csv.DictReader(f,delimiter='\t'))
    assert len(marks)==637
    for i,(doc,p,m,*_) in enumerate(data):
        row=marks[i]
        assert (row['doc'],int(row['p']),int(row['m']))==(doc,p,m)
        assert int(row['col'])==old[str(i)]['gold']
    full=list(range(len(data)))
    clear=[i for i,r in enumerate(marks) if r['risk']=='0']
    assert len(clear)==635
    def report(ids,l,k):
        stats=defaultdict(list)
        by=defaultdict(list)
        far=defaultdict(int)
        cost=[0]*6
        for i in ids:
            doc,p,m,cuts,records,nc=data[i]
            tops,pair,triple=records[l]
            s,anyflip,lastflip=pair if k==2 else triple if k==3 else (len(cuts)-1,False,False)
            n=1 if k==1 else s+1
            far[doc,p]=max(far[doc,p],cuts[s])
            cost[0]+=cuts[s]
            cost[2]+=n
            cost[3]+=n*nc
            cost[4]+=len(cuts)
            cost[5]+=len(cuts)*nc
            goal=[int(marks[i]['col'])]
            a,b=tops[s]==goal,tops[-1]==goal
            by[doc].append(int(a))
            stats['both' if a and b else 'win' if a else 'lost' if b else 'neither'].append(i)
            if s<len(cuts)-1:
                stats['early'].append(i)
                stats['early_ok' if a else 'early_wrong'].append(i)
                if anyflip:stats['any'].append(i)
                if lastflip:stats['changed'].append(i)
                elif anyflip:stats['back'].append(i)
                if not anyflip and not a:stats['fixed_wrong'].append(i)
        cost[1]=sum(far.values())
        assert len(stats['any'])==len(stats['back'])+len(stats['changed'])
        assert set(stats['win']+stats['lost'])<=set(stats['changed'])
        assert sum(map(sum,by.values()))==len(stats['both'])+len(stats['win'])
        return dict(tp=sum(map(sum,by.values())),macro=fmean(fmean(v)for v in by.values()),cost=cost,sets=dict(stats))
    res={scope:{method:[report(ids,l,k)for k in (1,2,3)] for l,method in enumerate(METHODS)}
        for scope,ids in (('all',full),('clear',clear))}
    ref=parse(D/'按需后读复核.json')['policies']['all16']
    for scope,vals in res.items():
        for name,(base,pair,triple) in vals.items():
            prior=ref['by_scope'][scope][name]
            assert (base['tp'],base['macro'])==(prior['tp'],prior['macro'])
            if scope=='all':assert base['cost'][:4]==ref['cost'][:2]+[637,8331]
    return dict(hashes=h,metrics=res)

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('make','check') and sys.argv[2] in ('1','2')
    out=audit(sys.argv[2])
    path=D/'连续首选复核.json'
    blob=(json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    if sys.argv[1]=='make':
        with path.open('xb')as f:f.write(blob)
    assert path.read_bytes()==blob
    print('scope method k tp macro independent/shared/readouts/scores/full reads/full scores early early_ok any changed back both win lost neither fixed_wrong')
    for scope,table in out['metrics'].items():
        for m,row in table.items():
            for k,g in enumerate(row,1):
                print(scope,m,k,g['tp'],round(g['macro']*100,2),g['cost'],
                    *[len(g['sets'].get(x,())) for x in 'early early_ok any changed back both win lost neither fixed_wrong'.split()])
    print('OK',digest(path))
