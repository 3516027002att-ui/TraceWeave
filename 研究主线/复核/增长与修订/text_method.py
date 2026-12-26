"""Frozen local rules. Each proposal carries the evidence and the comparison that it assumes."""
import re,json,argparse
from pathlib import Path
from prepare import read,HERE,verify
DEV=['2025Q4','2026Q1','2026Q2']
NEW=['2024Q1','2024Q2','2024Q3','2024Q4','2025Q1','2025Q2']
ITEM=re.compile(r'\b(?P<PCE>consumer spending|personal consumption expenditures)|\b(?P<I>(?:(?:gross )?private (?:domestic )?)?investment)\b|\b(?P<X>exports)\b|\b(?P<M>imports)\b|\b(?P<G>government (?:spending|consumption expenditures(?: and gross investment)?))\b',re.I)
SIGN=re.compile(r'\b(increases?|increased|rises?|grew|growth|higher|upward|up|rebound(?:ed)?|positive|decreases?|decreased|fell|lower|downward|down|declines?|declined|negative|drop(?:ped)?)\b',re.I)
UP=re.compile('increas|rise|grew|growth|higher|up|rebound|positive',re.I)
REV=re.compile(r'\b(?:revis\w*|previous estimate|second estimate|earlier estimate|previously estimated|updated estimate)\b',re.I)
GDP=re.compile(r'\breal (?:GDP|gross domestic product)\b',re.I)
LINK=re.compile(r'\b(?:reflect\w*|contribut\w*|led by|due to|driven by|offset\w*|accounted for|attribut\w*|subtraction|subtract\w*|mainly|primarily)\b',re.I)
END=re.compile(r'\b(?:GDP by (?:industry|state)|related economic measures|annual estimates|current-dollar GDP|real final sales|gross domestic purchases|price index|PCE prices|personal income|updates for|gross domestic income|real GDI|gross output|corporate profits|disposable personal income|profits from current)\b',re.I)
RESTART=re.compile(r'\b(?:sources of revisions?|updates? to (?:the )?GDP|technical notes|GDP estimates?|updates? to real GDP)\b',re.I)
RELATIVE=re.compile(r'\b(?:deceleration|acceleration|slowdown|turnaround|compared with (?:the|an?|a) |previous quarter)\b',re.I)
LOWER=re.compile(r'\b(?:fixed investment|inventory investment|nonresidential|residential investment|private domestic purchasers|in (?:the )?(?:price|prices)|price index|government social|led by|within (?:services|goods|investment|imports|exports))\b',re.I)

def addr(r,m):return [r['id'],m.start(),m.end(),m[0]]
def direction(m):return 1 if UP.match(m[0]) else -1
def clause(text,i):
    before=text[:i]
    # Do not cut decimal points or abbreviations.
    boundaries=[a.end() for a in re.finditer(r'(?<!\bU)(?<!U\.S)(?<!\d)\.\s+(?=[A-Z])|(?<=\d)\.\s+(?=[A-Z])|;\s+',before)]
    left=boundaries[-1] if boundaries else 0
    nextp=re.search(r'\.\s+(?=[A-Z])|;\s+',text[i:])
    return left,i+nextp.start() if nextp else len(text)
def propose(rows):
    target=None;enabled=True;out=[];cheap=[]
    for row in rows[1:]:
        t=row['text'];head=row['tag'].startswith('h')
        if head:
            if RESTART.search(t):enabled=True
            elif END.search(t) or 'annual' in t.lower():enabled=False
        total=GDP.search(t)
        if total and (enabled or RESTART.search(t)):
            target=addr(row,total);enabled=True
        if not enabled or target is None:continue
        if row['id']-target[0]>2 and not total:continue
        for m in ITEM.finditer(t):
            key=m.lastgroup;i=m.start()
            left,right=clause(t,i)
            prefix=t[left:i];suffix=t[m.end():right];s=t[left:right]
            nearby=list(SIGN.finditer(t,left,right))
            if not nearby:continue
            nearest=min(nearby,key=lambda a:min(abs(i-a.end()),abs(a.start()-m.end())))
            direct=dict(id=row['id'],who=key,rel='growth',effect=direction(nearest),
                        source=addr(row,m),marker=addr(row,nearest),parent=target)
            cheap.append(direct)
            if head or END.search(s) or re.search(r'(?:annual (?:level|estimate)|for the year|year as a whole|year [0-9]{4})',s,re.I):continue
            if key=='I' and re.match(r'\s+(?:advice|services|management|advisers?|companies|funds|income)\b',suffix,re.I):continue
            if LOWER.search(t[max(left,i-22):m.end()]):continue
            if RELATIVE.search(s) and not REV.search(s):continue
            # An explicit bridge or a same-sentence link to GDP is required.
            connectors=list(LINK.finditer(t,left,right))
            if not connectors:continue
            revs=list(REV.finditer(t,left,right))
            rel='revision' if revs else 'growth'
            prev=[a for a in nearby if a.end()<=i]
            following=[a for a in nearby if a.start()>=m.end()]
            # "Imports, which are a subtraction ..., increased" has a trailing predicate.
            if following and (key=='M' and 'subtraction' in s.lower() or
                              re.match(r'\s+(?:was |were |also |had )?(?:revised |estimated )?(?:increas|decreas|declin|up|down|fell|grew)',suffix,re.I)):
                use=following[0]
            elif prev:use=prev[-1]
            elif following:use=following[0]
            else:continue
            own=direction(use)
            sign=own*(-1 if key=='M' else 1)
            # Preserve the actual linkage token and comparison separately.
            bridge=min(connectors,key=lambda a:abs(i-a.start()))
            info=dict(direct,rel=rel,effect=sign,own=own,marker=addr(row,use),
                      bridge=addr(row,bridge),revision=addr(row,revs[0]) if revs else None,
                      subtract=bool(key=='M' and 'subtraction' in s.lower()))
            out.append(info)
        if END.search(t[:95]) and not GDP.search(t[:95]):enabled=False
    return dict(nearest=cheap,scoped=out)
def run(held=False):
    verify('提议前.json')
    if held:verify('文字前.json')
    out={}
    for k in NEW if held else DEV:
        source=read(HERE/'正文'/(k+'.json'))
        out[k]=propose(source)
        for label,items in out[k].items():
            print(k,label,' '.join(f"{a['id']}.{a['who']}{a['rel'][0]}{a['effect']:+}" for a in items))
            for rec in items:
                for seg in rec.values():
                    if isinstance(seg,list):
                        n,a,b,s=seg;assert source[n]['text'][a:b]==s and s
    return out
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();p.add_argument('--held',action='store_true')
    g=p.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=run(a.held)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
