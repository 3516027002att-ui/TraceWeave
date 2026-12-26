"""Use an identical first comparison, varying only its continuation."""
from itertools import product
from pathlib import Path
import hashlib,sys,json
HERE=Path(__file__).resolve().parent
QUESTIONS=['Was the current figure lower than the reference figure?', 'Was the current figure higher than the reference figure?',
           'Was the absolute difference smaller than $100 million?', 'Was the absolute difference greater than $100 million?',
           'Does the first "than" introduce a limit on the size of the gap?', 'Does the first "than" introduce the month used for comparison?']
def build():
    data=[]
    for w,f,k,a,o,b in product(range(2),repeat=6):
        item=['imports','exports'][k]
        subj=['February '+item,'The value of '+item+' in August'][w]
        ref=['January '+item,'the value of '+item+' in July'][w]
        amount=['$0.1 billion','$100 million'][w]
        stem=('The report was printed on recycled paper. ' if f else '')+subj+' '+['were','was'][w]+' '+['less','more'][a]+' than'
        tail=['less','more'][b]+' than '
        body=stem+' '+[amount+' '+tail+ref,ref+' by '+tail+amount][o]+'.'
        i=len(data);data.append(dict(id=f'{i//4:03}{i%4}',body=body,
            prompts=[body+'\n'+q+' Answer Yes or No.\nAnswer:' for q in QUESTIONS]))
    assert len(set(x['body'] for x in data))==64
    return json.dumps(data,ensure_ascii=False,indent=1).encode()
if __name__=='__main__':
    t=build();p=HERE/'inputs.json'
    if '--create' in sys.argv:
        with p.open('xb') as f:f.write(t)
    assert p.read_bytes()==t
    print(hashlib.sha256(t).hexdigest())
