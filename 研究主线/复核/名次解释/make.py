from pathlib import Path
from itertools import product
import json,hashlib,argparse
HERE=Path(__file__).resolve().parent
S=('North Carolina','Texas')
R=('fifth','sixth')
I=('professional, scientific, and technical services','finance and insurance')
PREFIX='Consider this hypothetical quarterly report. '


def build():
    old=json.loads((HERE.parent/'州名名次行业'/'inputs.json').read_bytes())[:8]
    rows=[]
    for base in old:
        q=base['body'].removeprefix(PREFIX).removesuffix('.').split('. ')
        assert len(q)==2 and len(set(a.split(',')[0] for a in q))==2
        for style,a,b in product(range(2),(-1,0,1),(-1,0,1)):
            if style and a==b==0:continue
            items=[]
            for clause,state in zip(q,(a,b),strict=True):
                items.append(clause+'.')
                if not state:continue
                if style:
                    v='accepted' if state==1 else 'rejected'
                    items.append(f'A reviewer proposed that this industry was the reason for this state’s rank. The report {v} this explanation.')
                else:
                    v='was' if state==1 else 'was not'
                    items.append(f'The report states that this industry {v} the reason for this state’s rank.')
            body=PREFIX+' '.join(items)
            questions=[f'In the state with the {r}-largest growth in personal income, was {i} the leading contributor to the increase in earnings?' for r,i in product(R,I)]
            questions+=[f'Does the report itself explicitly {verb} the claim that {i} was the reason a state ranked {r} in personal income growth?' for verb,r,i in product(['affirm','reject'],R,I)]
            rows.append(dict(id=f'{len(rows)//4:02}{len(rows)%4}',body=body,prompts=[body+'\n'+q+' Answer Yes or No.\nAnswer:' for q in questions]))
    assert len(rows)==len({r['body'] for r in rows})==136
    assert len(set(p for r in rows for p in r['prompts']))==1632
    return json.dumps(rows,ensure_ascii=False,indent=1).encode()


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--create',action='store_true')
    data=build();p=HERE/'inputs.json'
    if a.parse_args().create:
        with p.open('xb') as f:f.write(data)
    assert p.read_bytes()==data
    print(hashlib.sha256(data).hexdigest())
