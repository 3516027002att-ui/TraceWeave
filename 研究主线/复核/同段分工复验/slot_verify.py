"""Read-only audit for slot_job. Scores, printed XML links and the worker's candidate sets meet only here."""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import csv, json, sys
import slot_job as job
from cue_verify import parse,digest

D=job.D
LABELS=('T16','static','L12','T4')

def load(trial):
    folder=D/(job.name+'程序'+trial)
    dispatch=folder/'run.json'
    receipt=folder/'output/receipt.json'
    result=folder/'output/cues.json'
    u,v=map(parse,(dispatch,receipt))
    pins=parse(job.pin)['hash']
    assert pins==job.verify()
    assert (u['provider'],u['endpoint'],u['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    for record in u,v:
        assert record['exit']==0 and not record.get('aborted') and not record.get('issue') and not record['extra']
        assert record['inputs']=={k:digest(p) for k,p in job.inputs().items()}
    assert v['unchanged'] and v['run']==digest(dispatch) and v['output']==digest(result)
    assert u['outputs']=={'cue.py':v['source']} and v['source']==digest(folder/'cue.py')
    assert all(pins[k]==a for k,a in u['files'].items()) and v['launcher']==pins['cue_job.py']
    files=[Path(__file__),job.pin,dispatch,receipt,result,folder/'cue.py']
    return parse(result),{str(p.relative_to(D)):digest(p) for p in files}

def combine(x):
    return sum(x,F(0))/len(x)

def best(vec,banned):
    # An eligible entry has no other eligible value strictly dominating it by > epsilon.
    live=[i for i in range(len(vec)) if i!=banned]
    keep=[i for i in live if all(vec[i]>=vec[j]-1e-8 for j in live)]
    assert keep
    return keep

def audit(out,raw,old,marks,objects):
    assert len(out)==len(raw)==len(old)==len(marks)==637
    rows=[]
    for i,(branches,record,mark) in enumerate(zip(out,raw,marks,strict=True)):
        doc,p,m,b,end,reads=record
        prior=old[str(i)]
        refs=objects[doc]['objects']
        assert (doc,p,m)==(mark['doc'],int(mark['p']),int(mark['m'])) and int(mark['global'])==i
        assert len(reads)==6 and [reads[j][0]for j in (2,3)]==[min(b+a,end) for a in (4,16)]
        gold=int(mark['col'])
        assert prior['gold']==gold and refs[gold]['id']==mark['rid']
        R=[reads[3][5],reads[3][3],reads[3][4],reads[2][5]]
        assert all(len(x)==len(refs) for x in R)
        assert branches and [q[0]for q in branches]==prior['picks'][3][2]==best(R[0],None)
        lower=[[]for _ in LABELS]
        upper=[[]for _ in LABELS]
        hits=[[]for _ in LABELS]
        first=[]
        for a,*candidates in branches:
            assert type(a) is int and len(candidates)==4
            first.append(int(a==gold))
            for j,(v,x) in enumerate(zip(R,candidates,strict=True)):
                assert all(type(c)is int for c in x) and x==best(v,a)
                values=[int(gold in (a,c)) for c in x]
                hits[j].append(combine(values))
                lower[j].append(min(values))
                upper[j].append(max(values))
        mean=[combine(x) for x in hits]
        first=combine(first)
        assert all(first<=x<=1 for x in mean)
        bounds=[]
        for j in (0,1,3):
            # Same first choice. Allow all possible second tie resolutions on each side.
            l=min(a-b for a,b in zip(lower[2],upper[j],strict=True))
            h=max(a-b for a,b in zip(upper[2],lower[j],strict=True))
            assert l<=mean[2]-mean[j]<=h
            bounds.append([l,h])
        rows.append(dict(id=i,doc=doc,first=first,cover=mean,range=bounds,
                         ties=[len(branches)>1]+[any(len(a[j])>1 for a in branches)for j in range(1,5)]))
    return rows

def totals(rows):
    papers=defaultdict(list)
    for r in rows:papers[r['doc']].append(r)
    assert len(papers)==33
    def fields(r):return [r['first']]+r['cover']
    def agg(data):return [sum(x,F(0))for x in zip(*(fields(r) for r in data),strict=True)]
    cover=agg(rows)
    macro=[combine(x) for x in zip(*[[v/len(rs) for v in agg(rs)] for rs in papers.values()],strict=True)]
    result={}
    for k,j in enumerate((0,1,3)):
        changes={doc:agg(ds)[3]-agg(ds)[j+1] for doc,ds in papers.items()}
        plus=[r['id'] for r in rows if r['range'][k][0]==1]
        minus=[r['id'] for r in rows if r['range'][k][1]==-1]
        lo,hi=[sum(col)for col in zip(*(r['range'][k]for r in rows),strict=True)]
        result[LABELS[j]]=dict(net=cover[3]-cover[j+1],macro=macro[3]-macro[j+1],bounds=[lo,hi],
                               wins=plus,losses=minus,papers=changes)
    return dict(n=len(rows),count=cover,extra=[v-cover[0]for v in cover[1:]],macro=macro,
                ties=[sum(c)for c in zip(*(r['ties']for r in rows),strict=True)],comp=result)

def main(trial,create):
    out,checks=load(trial)
    with (D/'三套段号.tsv').open(encoding='utf8')as f:
        marks=list(csv.DictReader(f,delimiter='\t'))
    obj=parse(D/'原件逐处.json')
    raw=parse(job.inputs()['scores.json'])
    old=parse(D/'后读地址复核.json')['timeline']
    rs=audit(out,raw,old,marks,obj)
    risk=[r['id']for r,m in zip(rs,marks,strict=True) if int(m['risk'])]
    assert risk==[477,478]
    all_stats={'all':totals(rs),'clear':totals([r for r in rs if r['id']not in risk])}
    report=dict(hashes=checks,methods=LABELS,results=all_stats,rows=rs)
    blob=(json.dumps(report,default=str,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    dest=D/'第二名额复核.json'
    if create:
        with dest.open('xb')as f:f.write(blob)
    assert dest.read_bytes()==blob
    for name,stats in all_stats.items():
        print(name,'first',*LABELS)
        for key in ('count','extra','macro','ties'):
            print(key,*[round(float(v)*(100 if key=='macro' else 1),4)for v in stats[key]])
        for label,item in stats['comp'].items():
            print('L12 vs',label,'delta',round(float(item['net']),4),'macro pp',round(float(item['macro']*100),4),
                  'bounds',item['bounds'],'strict',len(item['wins']),len(item['losses']),
                  'papers +/-',sum(v>0 for v in item['papers'].values()),sum(v<0 for v in item['papers'].values()))
    for i in range(147,151):
        def lbl(c):return obj['d04']['objects'][c]['id'].split('.')[-1]
        print(i,lbl(int(marks[i]['col'])),[[lbl(a),*[[lbl(t)for t in x]for x in rest]]for a,*rest in out[i]])
    print('OK',digest(dest))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1] in ('make','check') and sys.argv[2] in ('1','2')
    main(sys.argv[2],sys.argv[1]=='make')
