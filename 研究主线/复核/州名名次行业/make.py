from pathlib import Path
from itertools import product
import argparse,json,hashlib

HERE=Path(__file__).resolve().parent
S=('North Carolina','Texas')
R=('fifth','sixth')
I=('professional, scientific, and technical services','finance and insurance')
STYLES=('A','B','C','Cr','D','Dr')
PREFIX='Consider this hypothetical quarterly report. '
LEAD='was the leading contributor to the increase in earnings.'


def build():
    article=json.loads((HERE.parent/'州别报告'/'article.json').read_bytes())
    rows=[]
    for t,first in product(STYLES,range(2)):
        for a,b in product(range(2),repeat=2):
            names=[first,first^1]
            other=names[::-1] if t.endswith('r') else names
            def rank(n):return f'{S[n]} had the {R[n^a]}-largest growth in personal income.'
            def ind(n):return f'In {S[n]}, {I[n^b]} {LEAD}'
            if t=='A':
                sentences=[f'In {S[n]}, the state with the {R[n^a]}-largest growth in personal income, {I[n^b]} {LEAD}' for n in names]
                if a==b==0:assert sentences==[article[13+n]['s'] for n in names]
            elif t=='B':sentences=[s for n in names for s in (rank(n),f'In that state, {I[n^b]} {LEAD}')]
            elif t=='C' or t=='Cr':sentences=[rank(n) for n in names]+[ind(n) for n in other]
            else:
                i,j=names
                k,l=other
                sentences=[f'{S[i]} and {S[j]} had the {R[i^a]}-largest and {R[j^a]}-largest growth in personal income, respectively.',
                f'In {S[k]} and {S[l]}, the leading contributors to the increase in earnings were {I[k^b]} and {I[l^b]}, respectively.']
            body=PREFIX+' '.join(sentences)
            questions=[f'Did {s} have the {r}-largest growth in personal income?' for s,r in product(S,R)]
            questions+=[f'In {s}, was {i} the leading contributor to the increase in earnings?' for s,i in product(S,I)]
            questions+=[f'In the state with the {r}-largest growth in personal income, was {i} the leading contributor to the increase in earnings?' for r,i in product(R,I)]
            questions+=[f'Does the text explicitly say that {i} was the reason a state ranked {r} in personal income growth?' for r,i in product(R,I)]
            rows.append(dict(id=f'{len(rows)//4:02}{len(rows)%4}',body=body,
                prompts=[body+'\n'+q+' Answer Yes or No.\nAnswer:' for q in questions]))
    assert len(rows)==len({r['body'] for r in rows})==48
    assert len(set(p for r in rows for p in r['prompts']))==768
    return json.dumps(rows,ensure_ascii=False,indent=1).encode()


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--create',action='store_true')
    data=build();p=HERE/'inputs.json'
    if a.parse_args().create:
        with p.open('xb') as f:f.write(data)
    assert p.read_bytes()==data
    print(hashlib.sha256(data).hexdigest())
