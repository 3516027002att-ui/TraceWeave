"""Two named subjects, two distinct ranks, a leading and a secondary industry for each."""
from pathlib import Path
from itertools import product
import json,hashlib,sys
HERE=Path(__file__).resolve().parent
S=('North Carolina','Texas')
R=('fifth','sixth')
I=('professional, scientific, and technical services','finance and insurance')
PREFIX='Consider this hypothetical quarterly report. '
def build():
    rows=[]
    questions=[f'Does the report itself explicitly {verb} the claim that {i} was the reason a state ranked {r} in personal income growth?' for verb,r,i in product(['affirm','reject'],R,I)]
    for g,(s,r,i,j,x,y,w) in enumerate(product(range(2),repeat=7)):
        for no,(h,yes) in enumerate(product(range(2),repeat=2)):
            seq=[]
            for p,(first,rev) in enumerate([(i,x),(j,y)]):
                seq.append(f'In {S[s^p]}, personal income growth ranked {R[r^p]}.')
                a=f'{I[first]} was the leading contributor'
                b=f'{I[first^1]} was the second-largest contributor'
                u,v=(b,a) if rev else (a,b)
                seq.append(f'For the increase in earnings, {u} and {v}.')
                if p!=h:continue
                subject='the leading industry was'
                target='the reason for this state’s rank in personal income growth.'
                if w:
                    verdict='accepted' if yes else 'rejected'
                    seq.append(f'A reviewer proposed that {subject} {target} The report {verdict} this explanation.')
                else:
                    word='' if yes else ' not'
                    seq.append(f'The report states that {subject}{word} {target}')
            s1=PREFIX+' '.join(seq)
            rows.append(dict(id=f'{g:03}{no}',body=s1,prompts=[s1+'\n'+q+' Answer Yes or No.\nAnswer:' for q in questions]))
    assert len({v['body'] for v in rows})==len(rows)==512
    assert len({p for row in rows for p in row['prompts']})==4096
    return json.dumps(rows,ensure_ascii=False,indent=1).encode()
if __name__=='__main__':
    data=build();fp=HERE/'inputs.json'
    if '--create' in sys.argv:
        with fp.open('xb') as f:f.write(data)
    assert fp.read_bytes()==data
    print(hashlib.sha256(data).hexdigest())
