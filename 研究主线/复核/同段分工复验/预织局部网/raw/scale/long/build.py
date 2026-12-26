"""Research-side only. Link names to earlier definitions, separately preserve later readings."""
from pathlib import Path
import sys
L=Path(__file__).resolve().parent
sys.path.insert(0,str(L.parent))
from corrected import *
from pool import utc
from collections import Counter
def sources(kind):
    if kind=='test':
        p=B/'hold'/'sources.json'
        assert read(B/'hold'/'source_lock.json')['source']==sha(p)
        yield from read(p).items()
        return
    seen=set()
    for batch in ('correct','new'):
        for name,q in read(B/batch/'researcher.json').items():
            if q.get('excluded')in ('dev','duplicate','other_type')or q['doi']in seen:continue
            seen.add(q['doi'])
            yield name,q
    assert len(seen)==449
rx=re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
starts=re.compile(r'^\s*(?:(?:Hypothesis|Hypotheses)\s*(?:\d+[a-z]?)?\s*[\(.:]?\s*)?\(?H[ \t]*([1-9]\d?[a-f]?)\b[.:)\s]*',re.I)
ends=re.compile(r'(?i)\b(?:support|reject|confirm|accept|verif|validat|prov|establishe|upheld|fail|in line|consistent|hold|substantiat|corroborat|eviden|invalid|valid)')
extra=re.compile(r'^(?:[-‐–]\d|\([a-f]\d?\))')
def sign(txt,hit):
    x=txt[:hit.start()];y=txt[hit.end():]
    a=re.search(r'(?i)\b(?P<v>(?:(?:did|does|do|can|could|was|is|were)\s+)?(?:not\s+)?(?:support(?:s|ed|ing)?|reject(?:s|ed|ing|ion)?|confirm(?:s|ed|ing)?|validat(?:es?|ing|ed)|verif(?:y|ies|ied|ying)|accept(?:s|ed|ing)?))\s+(?:(?:for|of|to)\s+)?(?:(?:the|our|research|following|hypothesis|hypotheses)\s+)*$',x)
    b=re.match(r'(?i)^\s*(?:(?:hypothesis|of (?:the |current )?(?:research |research study |study ))\s*)?(?:is|was|were|are|has been|have been|did)\s+(?P<v>(?:not )?(?:supported|receive support|confirmed|validated|accepted|rejected|verified))\b',y)
    if bool(a)==bool(b):return None
    p=a or b
    v=p['v'].lower()
    if 'reject'in v and 'not 'in v:return None
    return dict(direction='negative'if 'reject'in v or 'not 'in v else 'positive',phrase=p[0],side='before'if a else 'after')
def article(q,tk):
    p=D/q['path'];assert sha(p)==q['source']
    b=ET.parse(p).getroot().find('body')
    banned={x for u in b.iter()if u.tag in ('table-wrap','fig','caption','table-wrap-foot','table')for x in u.iter('p')}
    pars=[(i,text(t).strip())for i,t in enumerate(b.iter('p'))if t not in banned]
    defs={};later=[];drops=Counter()
    for i,s in pars:
        if not s:continue
        a=starts.match(s);matches=list(rx.finditer(s))
        if a and len(matches)==1 and len(s)>a.end()+8 and not re.match(r'(?i)^(?:is|was|has been|cannot|were|can be|thus)\b',s[a.end():]):
            m=matches[0]
            if extra.match(s[m.end():]):drops['subid']+=1;continue
            defs.setdefault(m[1],[]).append((i,s,m,a.end()));continue
        for m in matches:
            if extra.match(s[m.end():]):drops['subid']+=1;continue
            if ends.search(s[max(0,m.start()-90):m.end()+90]):
                if re.search(r'[+−×=<>*/α-]$',s[:m.start()])or re.match(r'^[+−×=<>*/α-]',s[m.end():]):
                    drops['equation']+=1;continue
                later.append((i,s,m))
    if len(defs)<2:return 'few_defs',dict(drops)
    if any(len(v)>1 for v in defs.values()):return 'nonunique_def',dict(drops)
    earliest=min(v[0][0]for v in defs.values());last=max(v[0][0]for v in defs.values())
    late=[r for r in later if r[0]>last and r[2][1]in defs]
    if not late:return 'no_use',dict(drops)
    full=parse(p)[0]
    # Reproduce XML element order, even when a table repeats the hypothesis verbatim.
    cursor=0;pos={}
    for i,s in pars:
        if not s:continue
        r=full.find(s,cursor)
        if r<0:
            if i in [v[0][0]for v in defs.values()]+[v[0]for v in late]:return 'paragraph_missing',dict(drops)
            continue
        pos[i]=r;cursor=r+len(s)
    start=max(0,pos[earliest]-256)
    stop0=pos[late[-1][0]]+len(late[-1][1])
    stop=min(len(full),stop0+1024)
    for x in [start,pos[earliest]]:
        cut=stop
        while True:
            tokens=tk['qwen'].encode(full[x:cut],add_special_tokens=False)
            if len(tokens.ids)<=16384:break
            cut=x+tokens.offsets[16383][0]
        if cut>=stop0:break
    raw=full[x:cut]
    assert tk['dec'].encode(raw,add_special_tokens=False).ids==tokens.ids
    def row(i,s,m):
        j=pos[i]-x
        assert j>=0
        return dict(p=i,block=[j,j+len(s)],label=[j+m.start(),j+m.end()],code=m[1],raw=s[m.start():m.end()])
    records={}
    for code,V in defs.items():
        i,s,m,end=V[0];a=row(i,s,m);a['claim']=[a['block'][0]+end,a['block'][1]]
        if a['block'][1]>len(raw):return 'defs_out',dict(drops)
        assert raw[slice(*a['label'])]==a['raw'] and raw[slice(*a['claim'])]==s[end:]
        records[code]=a
    refs=[]
    for i,s,m in late:
        a=row(i,s,m)
        if a['block'][1]>len(raw):drops['use_out']+=1;continue
        assert raw[slice(*a['label'])]==a['raw'] and raw[slice(*a['block'])]==s
        a.update(local=sign(s,m),first=not any(r['code']==a['code']for r in refs),alone=rx.search(s[:m.start()])is None)
        refs.append(a)
    if not refs:return 'no_visible_use',dict(drops)
    return dict(defs=records,refs=refs,n=len(tokens.ids),bounds=[x,cut],hash=sha_text(raw),drops=dict(drops)),raw
def build(kind,write):
    a=L/kind
    if write:(a/'text').mkdir(parents=True)
    tk=tokenizers();docs={};texts={};cnt=Counter();drops=Counter()
    for k,q in sources(kind):
        r,v=article(q,tk)
        doc=docs[k]={j:q[j]for j in ('doi','path','source')}
        if isinstance(r,str):
            doc.update(reason=r,drops=v);cnt[r]+=1;drops.update(v)
        else:
            doc.update(r);h=r['hash'];assert h not in texts
            texts[h]=v;cnt['included']+=1;drops.update(r['drops'])
    assert len(docs)==len(set(q['doi']for q in docs.values()))
    if kind=='test':assert not {q['doi']for q in docs.values()}&{q['doi']for q in read(L/'dev/private.json').values()}
    if write:
        put(a/'private.json',docs)
        for h,s in texts.items():
            with (a/'text'/(h+'.txt')).open('xb')as f:f.write(s.encode())
    assert read(a/'private.json')==docs
    assert all(sha(a/'text'/(h+'.txt'))==h for h in texts)
    longest=max((v for v in docs.values()if 'hash'in v),key=lambda v:v['n'])
    pin=dict(plan=sha(L/'design.md'),graph=sha(a/'private.json'),code=sha(Path(__file__)),parent=sha(B/'corrected.py'),counts=dict(cnt),drops=dict(drops),order=sorted(texts),longest=longest['hash'],maxlen=longest['n'],tokens=sum(v.get('n',0)for v in docs.values()),defs=sum(len(v.get('defs',{}))for v in docs.values()),refs=sum(len(v.get('refs',[]))for v in docs.values()),first=sum(r['alone']and r['first']for v in docs.values()for r in v.get('refs',[])))
    if write:put(a/'input.json',pin)
    assert read(a/'input.json')==pin
    print(kind,{k:v for k,v in pin.items()if k not in ('order','plan','code','parent')})
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')and sys.argv[2]in ('dev','test')
    build(sys.argv[2],sys.argv[1]=='write')
