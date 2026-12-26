"""Independent set-of-characters reconstruction of the rescanning queue."""
import argparse,json,re
from collections import Counter,defaultdict
from pathlib import Path
from text_method import HERE,read,verify
def words(s):return set(re.findall(r'[a-z]{4,}',s.lower()))
def ranks(row):
    return {k:list(dict.fromkeys(x['p'] for x in sorted(row,key=op))) for k,op in
        [('first',lambda x:x['start']*0),('share',lambda x:-x['shared']),
         ('shape',lambda x:(-x['shaped'],-x['scope'],-x['shared']))]}
def audit():
    for f in ['回读前.json','回读封存.json','文字提议封存.json']:verify(f)
    ref=read(HERE/'回读/rescan.json');quotes=read(HERE/'引文核对.json')
    out={};assert set(ref)==set(quotes)
    for key,info in quotes.items():
        doc=read(HERE/'正文'/(key+'.json'))
        covered=defaultdict(set);vocabulary=set();attached=defaultdict(list)
        for n,group in info['addr'].items():
            for p,[(i,j)],s in group:
                assert doc[p]['text'][i:j]==s
                vocabulary |= words(s);covered[p].update(range(i,j))
                attached[p].append([int(n),i,j])
        rows=[];occ=[]
        for el in doc:
            p=el['id'];t=el['text'];a=0
            for m in re.finditer(r'(?<!U\.S\.)(?<=\.) +(?=[A-Z])|\Z',t):
                b=m.start();s=t[a:b];lo=s.lower()
                if re.search(r'\boffset\b',lo):
                    letters={i for i in range(a,b) if t[i] in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'}
                    residue=letters-covered[p];w=words(s)
                    shape=int({'upward','downward','goods','services'}<=w and 'partly offset by' in lo)
                    scope=int(any((prefix+x) in lo for prefix in ['within ','revision to '] for x in ['imports','exports','consumer spending']))
                    occ.append(dict(p=p,start=a,end=b,letters=len(letters),uncovered=len(residue),
                        quoted=sorted({n for n,u,v in attached[p] if u<b and v>a}),shape=shape,
                        phrase_covered=[set(range(a+h.start(),a+h.end()))<=covered[p] for h in re.finditer('offset',lo)]))
                    if residue:rows.append(dict(p=p,start=a,end=b,s=s,shared=len(w&vocabulary),shaped=shape,scope=scope))
                a=m.end()
        order=ranks(rows)
        assert ref[key]==dict(candidates=rows,**order),(key,ref[key],rows,order)
        out[key]=dict(occurrences=occ,orders=order)
        print(key,len(occ),len(rows),order)
    # Development anchors were specified before inspecting the new ordering.
    targets={'2024Q4':[20],'2025Q2':[28,29]}
    budget={}
    for method in ['first','share','shape']:
        for k in [0,1,2]:
            picked={q:o['orders'][method][:k] for q,o in out.items()}
            prev=[];found=[];miss=[]
            for q,ids in targets.items():
                for p in ids:
                    [occ]=[h for h in out[q]['occurrences'] if h['p']==p and h['shape']]
                    group=prev if not occ['uncovered'] else found if p in picked[q] else miss
                    group.append([q,p])
            budget[method+str(k)]=dict(picked=picked,reads=sum(map(len,picked.values())),fully_quoted=prev,found=found,miss=miss)
            print(method,k,sum(map(len,picked.values())),prev,found,miss)
    return dict(quarters=out,budget=budget)
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=audit()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
