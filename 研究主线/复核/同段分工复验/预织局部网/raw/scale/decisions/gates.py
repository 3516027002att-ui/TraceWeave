"""Secondary audit. Freeze prefix-only trigger masks before any scoring. Count off-target triggers too."""
from pathlib import Path
import json,sys,re,hashlib,collections
def read(p):return json.loads(p.read_bytes())
def put(p,r):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(r,f,allow_nan=False,ensure_ascii=False,indent=1)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
DOT=re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.')
NUMBER=re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
def derive(text,spans,chosen):
    # Offline check of potential triggers at all bare decimal points, including section numbers.
    matches=list(NUMBER.finditer(text));by={m.start():m for m in matches}
    pos={u[0]:j for j,u in enumerate(spans)if u[2]=='num'}
    assert list(pos)==list(by)
    pre={item['j']:item for item in chosen if item['mode']=='pre'}
    def opposite(i):
        k=text.rfind('\n',0,i)+1
        return '\t'in text[k:i]or '\t'in text[:max(0,k-1)].rsplit('\n',1)[-1]
    data=[];tot=collections.Counter()
    for dot in DOT.finditer(text):
        tot['dot']+=1
        left=dot.start()
        prev=[q for q in matches if q.end()<left and q[0].startswith(dot[0])]
        # this tempering condition is not a model read, only a coverage audit.
        if prev:tot['seen_prefix']+=1
        if left not in by:
            tot['not_decimal']+=1
            if prev:tot['missed_trigger']+=1
            continue
        j=pos[left]
        if j not in pre:
            tot['not_proposed']+=1;continue
        p=pre[j];tot['proposed']+=1
        if len(p['top'])<2 or p['nids']<2:continue
        tot['compete']+=1
        assert [int(opposite(spans[i][0])!=opposite(left))for i in p['top']]==p['cross']
        cross=[c for c,u in zip(p['copied'],p['cross'],strict=True)if u]
        rule=len(cross)>=2 and not any(cross)
        tot['rule']+=int(rule)
        data.append([j,rule,int(not opposite(left)),sum(p['cross']),sum(bool(x)for x in cross)])
    assert len(data)==sum(len(y['top'])>=2 and y['nids']>=2 for y in pre.values())
    return data,tot
def main():
    src=Path('data');tot=collections.Counter();rows={}
    for d in sorted(src.iterdir()):
        assert sha(d/'input.txt')==d.name
        raw=(d/'input.txt').read_bytes().decode()
        got,v=derive(raw,read(d/'read.json')['spans'],read(d/'picks.json'))
        rows[d.name]=got;tot.update(v)
    put(Path('out.json'),dict(totals=dict(tot),windows=rows))
if __name__=='__main__':main()
