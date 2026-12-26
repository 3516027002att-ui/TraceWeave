"""Verify full-vs-prefix encoding at published token endpoints of one cached paragraph."""
from check_cell_tokens import HERE, local, file_digest
from hashlib import sha256
import os,json

def check():
    if not __debug__:raise SystemExit("requires assertions")
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from tokenizers import Tokenizer
    p,d=local("qwen")
    with p.open("rb") as h:assert file_digest(h,'sha256').hexdigest()==d
    m=Tokenizer.from_file(str(p))
    data=(HERE/'原位续接'/'pack.json').read_bytes()
    old=json.loads((HERE/'两处标记读数.json').read_bytes())
    assert old['hashes']['tokenizer']==d and old['hashes']['原位续接/pack.json']==sha256(data).hexdigest()
    s=json.loads(data)['t08']['p'][22]
    def enc(t):return m.encode(t,add_special_tokens=False)
    x=enc(s)
    assert [s[a:b]for a,b in x.offsets]==old['tokens']
    assert (len(s),len(x.ids))==(354,67)
    ends={j:i for i,(a,j) in enumerate(x.offsets)}
    issues=[]
    for k in range(1,len(s)+1):
        online=enc(s[:k]).ids
        selected=[v for v,(_,j) in zip(x.ids,x.offsets,strict=True) if j<=k]
        if online!=selected:issues.append(k)
    assert len(ends)==len(x.ids) and set(issues)==set(range(1,len(s)+1))-ends.keys()
    spots=sorted(set(i for key in ('left','REF','right','noun','stop') for pair in old['groups'][key] for i in pair))
    assert spots==[3,4,5,10,16,54,61,62,63,66]
    print('t08 P88 token endings matching',len(ends),'interior cuts differing',len(issues))
    print('reported (token index, exclusive char end)', [(i,x.offsets[i][1]) for i in spots])

if __name__=='__main__':check()
