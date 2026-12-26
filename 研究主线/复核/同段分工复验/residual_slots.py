"""Post-hoc identities, not independent samples. Only sealed, already-scored rows."""
import hashlib,json,csv
from pathlib import Path
from fractions import Fraction
from collections import defaultdict
from statistics import mean
D=Path(__file__).resolve().parent

def get(name,digest):
    data=(D/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==digest
    return data

def main():
    v=json.loads(get('局部文字复核.json','8f229b87995373e87fab4739ba88cb6d13eed42880f745d1f3a8cd77a926fb12'))
    b=json.loads(get('第二名额复核.json','3a16a0c9f22b88af82f9399b2f7c6f4a63cbd61013b704893d2f1d3bb6bc8f9e'))
    marks=list(csv.DictReader(get('三套段号.tsv','d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141').decode().splitlines(),delimiter='\t'))
    assert len(marks)==len(v['rows'])==len(b['rows'])==637
    def show(label,idx):
        print(label,len(idx),'sites',len({(marks[i]['doc'],marks[i]['body_p']) for i in idx}),'paragraphs',
              len({marks[i]['rid']for i in idx}),'targets',len({marks[i]['doc']for i in idx}),'articles')
        if len(idx)<=33:print(idx)
    vals=[]
    for i,(r,s,m)in enumerate(zip(v['rows'],b['rows'],marks,strict=True)):
        assert i==r['i']==s['id']==int(m['global']) and r['doc']==s['doc']==m['doc']
        assert s['cover'][:3]==[r['probs'][k] for k in (0,4,5)]
        vals.append(list(map(Fraction,r['probs']+[s['cover'][3]])))
    for j,label in enumerate(('words','static','T4')):
        by=defaultdict(list)
        for r in b['rows']:by[r['doc']].append(r['range'][j])
        bounds=[100*mean([mean([row[k] for row in ds]) for ds in by.values()])for k in (0,1)]
        print(label,'paper bounds (pp)',[round(v,4)for v in bounds])
    for name in ('all','clear'):
        ids=[i for i in range(len(marks)) if name=='all'or marks[i]['risk']=='0']
        saved=[i for i in ids if vals[i][5]==1 and vals[i][0]==0]
        assert saved==v['results'][name]['vs'][0]['win']
        residual=[i for i in ids if vals[i][5]==1 and max(vals[i][:4])==0]
        assert residual==v['results'][name]['missing']
        unique=[i for i in residual if vals[i][4]==vals[i][6]==0]
        show(name+' strict',saved)
        show('vs four text',residual)
        show('vs four + T4 + static',unique)
        show('all four text win, L12 loses',[i for i in ids if min(vals[i][:4])==1 and vals[i][5]==0])
        show('one or more text wins, L12 loses',[i for i in ids if max(vals[i][:4])==1 and vals[i][5]==0])
        show('all four text & L12 fail',[i for i in ids if max(vals[i][:4]+[vals[i][5]])==0])
    print('OK')

if __name__=='__main__':
    assert __debug__
    main()
