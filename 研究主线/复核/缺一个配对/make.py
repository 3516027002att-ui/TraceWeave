from itertools import permutations,product
from pathlib import Path
import json,hashlib,argparse
HERE=Path(__file__).resolve().parent
PAN='abc'
COL=['red','green','yellow']
SEQ=list(permutations(range(3)))


def build():
    items=[]
    for style,turn,flip,o in product(range(2),range(2),range(2),range(6)):
        group=len(items)//6
        for a,miss in enumerate(SEQ):
            body=['Consider this fictional legend.']
            for i in SEQ[o]:
                dirs=[('increase','decrease')[(flip+i+h)%2] for h in range(2)]
                pairs=list(zip([c for j,c in enumerate(COL) if j!=miss[i]],dirs))
                (x,u),(y,v)=pairs[::-1] if turn else pairs
                desc=(f'{x} indicates an {u} and {y} indicates an {v}.' if not style else
                      f'{x} and {y} indicate an {u} and an {v}, respectively.')
                body.append((f'In panel ({PAN[i]}), '+desc).replace('an decrease','a decrease'))
            s=' '.join(body)
            prompts=[]
            for lett,c in product(PAN,COL):
                prompts.append(s+f'\nDoes the text explicitly give a meaning for {c} in panel ({lett})? Answer Yes or No.\nAnswer:')
                prompts.append(s+f'\nAccording to the text, in panel ({lett}), {c} means a change in the following direction:')
            items.append(dict(id=f'{group:02}{a}',body=s,prompts=prompts))
    assert len(items)==len({r['body'] for r in items})==288
    return json.dumps(items,ensure_ascii=False,indent=1).encode()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--create',action='store_true')
    a=p.parse_args();data=build(); f=HERE/'inputs.json'
    if a.create:
        with f.open('xb') as g:g.write(data)
    assert f.read_bytes()==data
    print(len(data),hashlib.sha256(data).hexdigest())
