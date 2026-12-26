"""Verify proposal files against the frozen text, without looking at workbook values."""
import argparse,json
from pathlib import Path
from text_method import HERE,read,verify,NEW,DEV
def audit():
    for fn in ['开读前.json','文字提议封存.json']+['提议%d封存.json'%i for i in range(3)]:verify(fn)
    out={}
    for i in range(3):
        d=HERE/f'提议{i}';obj=read(d/'result.json');assert set(obj)=={'A','B'}
        for tag in ['A','B']:
            k=NEW[i+(3 if tag=='B' else 0)]
            doc=read(HERE/'正文'/(k+'.json'));assert read(d/(tag+'.json'))==doc
            claims=obj[tag];assert len(claims)<=16
            assert [x['n'] for x in claims]==list(range(1,len(claims)+1))
            addr={};edges=[];bad=0;quote=0;multi=0
            for x in claims:
                assert x['quotes']
                a=addr[x['n']]=[]
                for j,s in x['quotes']:
                    quote+=1;assert s and doc[j]['id']==j
                    t=doc[j]['text'];hits=[u for u in range(len(t)) if t.startswith(s,u)]
                    bad+=int(not hits);multi+=int(len(hits)>1)
                    a.append([j,[[u,u+len(s)] for u in hits],s])
                for e in x['next']:
                    assert 1<=e<=len(claims) and e!=x['n']
                    edges.append([x['n'],e])
            out[k]=dict(n=len(claims),count=quote,bad=bad,multi=multi,edges=edges,
                        addr={str(j):x for j,x in addr.items()})
            print(k,len(claims),quote,bad,multi,len(edges))
    return out
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=audit()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
