"""Audit reselectable titles against archived top sets. No fresh model reads."""
import sys,csv,json
from pathlib import Path
from statistics import fmean
from collections import defaultdict,Counter
import slate_job as job
import slate_fix
from cue_verify import parse,digest
D=job.D
METHODS=['h0','h12','words']

def load(trial):
    folder=D/(job.name+'程序'+trial)
    sealed=parse(job.pin)['hash']
    assert job.verify()==sealed
    a,b=folder/'run.json',folder/'output/receipt.json'
    r,t=parse(a),parse(b)
    assert (r['provider'],r['endpoint'],r['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    for item in (r,t):assert not item['exit'] and not item.get('issue') and not item.get('aborted') and not item['extra']
    assert t['unchanged'] and t['run']==digest(a)
    assert all(sealed[x]==v for x,v in r['files'].items())
    assert r['inputs']==t['inputs']=={n:digest(p)for n,p in job.inputs().items()}
    assert r['outputs']=={'cue.py':digest(folder/'cue.py')} and t['original']==r['outputs']['cue.py']
    assert t['launcher']==digest(Path(slate_fix.__file__))
    assert (folder/'output/local.py').read_bytes()==slate_fix.fixed()
    assert t['source']==digest(folder/'output/local.py')
    path=folder/'output/cues.json'
    assert digest(path)==t['output']
    return parse(path),{p.name:digest(p)for p in [Path(__file__),job.pin,a,b,folder/'cue.py',path]}

def ranked(values,n):
    if n==0:return [],[]
    # Membership by count of strictly dominating and near-tied alternatives.
    # Use the locked boundary definition for groups of near-equal values.
    level=next(x for x in set(values) if sum(v>x for v in values)<n<=sum(v>=x for v in values))
    sure=[j for j,v in enumerate(values) if v>level+1e-8]
    maybe=[j for j,v in enumerate(values) if v>=level-1e-8]
    if len(maybe)==n:sure=maybe
    return sure,maybe

def main(trial):
    got,h=load(trial)
    old=parse(D/'后读地址复核.json')['timeline']
    raw=parse(job.inputs()['scores.json'])
    assert len(got)==len(raw)==len(old)==637
    units=[]
    for i,(line,arr) in enumerate(zip(raw,got,strict=True)):
        d,p,m,b,e,read=line
        x=old[str(i)]
        ends=[v[0] for v in read[:4]]
        idx=[ends.index(y)for y in sorted(set(ends))]
        assert [ends[j]for j in idx]==sorted({min(b+t,e)for t in (0,1,4,16)})
        assert len(arr)==3
        method=[]
        for l,out in enumerate(arr):
            tops=[x['picks'][j][l]for j in idx]
            choices=[]
            for k in (2,3):
                last=next((r for r in range(k-1,len(tops)) if len(tops[r])==1 and
                    tops[r-k+1:r+1]==[tops[r]]*k),len(tops)-1)
                choices.append(sorted(set(tops[r][0] for r in (last,len(tops)-1) if len(tops[r])==1)))
            choices.append(sorted(set(t[0]for t in tops if len(t)==1)))
            assert len(out)==3
            for proposed,(vals,lo,hi) in zip(choices,out,strict=True):
                assert proposed==vals and all(type(v) is int for seq in (vals,lo,hi)for v in seq)
                assert (lo,hi)==ranked(read[3][l+3],len(proposed))
                assert len(lo)<=len(vals)<=len(hi)
            method.append(out)
        units.append(method)
    with (D/'三套段号.tsv').open(encoding='utf8')as f:marks=list(csv.DictReader(f,delimiter='\t'))
    assert len(marks)==len(units)
    for i,row in enumerate(marks):
        assert int(row['col'])==old[str(i)]['gold'] and row['doc']==raw[i][0]
    base=parse(D/'停读分歧复核.json')['results']
    results={}
    for scope in ('all','clear'):
        idx=[i for i,r in enumerate(marks) if scope=='all' or r['risk']=='0']
        for m,method in enumerate(METHODS):
            for mode,rule in enumerate((2,3,'all')):
                key=f'{scope}.{method}.{rule}'
                hist=Counter()
                hit,low,high=set(),set(),set()
                ties=[]
                by=defaultdict(list)
                for i in idx:
                    y=int(marks[i]['col'])
                    group=units[i][m][mode]
                    hist[len(group[0])]+=1
                    if group[1]!=group[2]:ties.append(i)
                    for s,g in zip((hit,low,high),group,strict=True):
                        if y in g:s.add(i)
                    by[marks[i]['doc']].append(tuple(int(y in s)for s in group))
                if mode<2:assert len(hit)==base[key]['best']
                assert low<=high
                results[key]=dict(total=len(idx),hist=dict(hist),count=sum(k*n for k,n in hist.items()),
                    score=[len(s)for s in (hit,low,high)],macro=[fmean(fmean(v[j]for v in r) for r in by.values())for j in range(3)],
                    ties=ties,win=sorted(hit-high),lost=sorted(low-hit),uncertain=sorted(high-low),
                    shared=sorted(hit&low),best_only=sorted(hit&high-low))
                assert len(hit)==len(hit-high)+len(hit&low)+len(hit&(high-low))
    return dict(hashes=h,results=results)

if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('make','check')and sys.argv[2]in ('1','2')
    out=main(sys.argv[2])
    path=D/'保留早选复核.json'
    blob=(json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    if sys.argv[1]=='make':
        with path.open('xb')as f:f.write(blob)
    assert path.read_bytes()==blob
    print('scope/method/rule n cost coverage/history/lower/upper macro, ties wins losses unknowns')
    for key,r in out['results'].items():
        print(key,r['total'],r['count'],r['score'],[round(v*100,2)for v in r['macro']],
              *[len(r[z]) for z in ('ties','win','lost','uncertain')])
    print('OK',digest(path))
