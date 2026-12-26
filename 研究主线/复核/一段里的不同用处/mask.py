"""Create the fixed, marker-visible role task. The scorer key is not a reader input."""
import sys,secrets,re,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'隐去图表编号'
sys.path.insert(0,str(PRE))
from blind import extract,OMIT,EXCLUDED,NUMITEM,WORD,SNUM,WEB,collect,parse,text,outside,sources,verify,read,sha
DEV='t0 i0 h0 t1 t2 i2 i3 h1 h2'.split()
TEST='h4 h5 h7 i4 i5 i7 t5 t6'.split()
ALL=DEV+TEST
MARK='[REF]'
MISSING='missing'
CODES='blra'
def store(p,what,verify_only):
    path=HERE/p
    if verify_only:assert read(path)==what,p
    else:
        with path.open('x',encoding='utf8')as f:json.dump(what,f,ensure_ascii=False,allow_nan=False,indent=1)
def words_and_sites(s):
    items=list(re.finditer(r'\S+',s))
    tokens=[t for t in items if t.group()!=MARK]
    spots=[t for t in items if t.group()==MARK]
    assert len(spots)==s.count(MARK) and spots
    return tokens,spots
def windows(s):
    toks,spots=words_and_sites(s)
    for spot in spots:
        left=[t for t in toks if t.end()<=spot.start()][-24:]
        right=[t for t in toks if t.start()>=spot.end()][:24]
        yield {'b':left+right,'l':left,'r':right,'a':toks}
def local_words(s):return [' '.join(t.group()for t in line)or MISSING for v in windows(s)for line in v.values()]
def mask(p):
    marks=[]
    def rec(x):
        if x.tag=='xref' and x.get('ref-type')in ('fig','table'):
            marks.append(x);return ' '+MARK+' '
        if x.tag in OMIT|EXCLUDED:return ' '
        return (x.text or '')+''.join(rec(y)+(y.tail or '')for y in x)
    s=WEB.sub(' ',rec(p))
    for q in SNUM,NUMITEM,WORD:s=q.sub(' ',s)
    s=' '.join(s.split())
    assert len(marks)==s.count(MARK)
    return s,marks
def danger(s):
    # detect bare panel numbers, an immediate list continuation or a range between two retained marks
    return bool(re.search(r'(?i)(?:\b\d+\.[IVX]+\.[a-z]\b|\[REF\]\s*[–—-]\s*\[REF\]|\[REF\]\s*(?:and|to|through|[,;/–—-])\s*[Ss]?[0-9]+(?:[.][IVX]+)?[a-z]?\b|\b(?:tables?|fig(?:ure)?s?)\.?\s*\d)',s))
def prep(k,doc,perm):
    candidates,_,objs,_,_=collect(doc)
    assert sorted(perm)==list(range(len(objs)))
    ids=[objs[t].get('id') for t in perm]
    assert len(set(ids))==len(ids)>0 and all(ids)
    raw=[extract(objs[t].find('caption'))for t in perm]
    f=[s or MISSING for s in raw]
    missing=[i for i,s in enumerate(raw)if not s]
    caprisk=[i for i,s in enumerate(raw)if danger(s)]
    plain=[];rows=[];parents=[];labels=[];extra=[]
    for pos,p in enumerate(candidates):
        assert p.getparent().tag in ('sec','body') and outside(p,EXCLUDED)
        s,ms=mask(p)
        if not ms:continue
        n=len(plain);plain.append(s);parents.append(pos)
        _,spots=words_and_sites(s)
        r=danger(s)
        for a,t in zip(ms,spots,strict=True):
            js=list(dict.fromkeys(a.get('rid','').split()))
            kind=a.get('ref-type');tag='fig' if kind=='fig' else 'table-wrap'
            j=ids.index(js[0]) if len(js)==1 and js[0]in ids else -1
            if j>=0 and objs[perm[j]].tag!=tag:j=-1
            at=len(re.findall(r'[A-Za-z0-9]+',s[:t.start()].replace(MARK,' ')))
            rows.append(dict(p=n,j=j,risk=r,at=at,kind=kind))
            labels.append(dict(target=js,label=text(a),char=t.start()))
    assert plain and rows
    gold=dict(m=len(ids),slots=rows)
    return dict(p=plain,f=f),gold,dict(doc=k,order=perm,ids=ids,parents=parents,labels=labels,caprisk=caprisk,empty=missing)
def main(check):
    assert __debug__
    verify(HERE/'登记.json')
    _,files=sources()
    assert sorted(read(PRE/'目录审查.json')['candidates'])==sorted(ALL)
    package={};key={};extras={};lex={};counts={};public=HERE/'盲包'
    if not check:public.mkdir()
    for k in ALL:
        doc=parse(files[k])
        if check:perm=read(HERE/'地址.json')[k]['order']
        else:
            perm=list(range(len(collect(doc)[2])))
            secrets.SystemRandom().shuffle(perm)
        pack,gold,meta=prep(k,doc,perm)
        package[k]=pack;key[k]=gold;extras[k]=meta
        store(public/(k+'.json'),pack,check)
        lex[k]=dict(p=[s for t in pack['p'] for s in local_words(t)],f=pack['f'])
        assert len(lex[k]['p'])==len(gold['slots'])*4
        counts[k]=dict(p=len(pack['p']),f=len(pack['f']),sites=len(gold['slots']),
            long=max(map(len,pack['p']+pack['f'])),risk=sum(danger(t)for t in pack['p']),caption_flags=len(meta['caprisk']),blank=len(meta['empty']))
    for name,x in [('pack',package),('answers',key),('地址',extras),('局部',lex),('视图检查',counts)]:store(name+'.json',x,check)
    print(len(package),sum(c['sites']for c in counts.values()),sum(c['p']for c in counts.values()),sum(c['f']for c in counts.values()))
if __name__=='__main__':
    assert sys.argv[1:]in (['--make'],['--check'])
    main(sys.argv[1]=='--check')
