"""Create reader-only views, keeping the permutation separate. Never write targets to the reader folder."""
from structure import *
import secrets
MAIN=['t1','t2','i2','i3']
DEV=['t0','i0','h0']
SHORT=['h1','h2']
ALL=DEV+MAIN+SHORT
# Only in the diagnostic, not in the main view.
DISCARD=set('fig figs figure figures table tables tab tabs shown shows show showing report reports reported present presents presented plotted plot below following above summarizes summarized illustrate illustrated depicts depicted see column columns row rows panel panels respectively indicates indicated given lists listed exhibit exhibits graph graphs appendix online supporting supplementary information'.split())
NUMBER=r'(?:[sS]?\d+(?:\.\d+)?[A-Za-z]?|[IVX]+)'
ITEM=r'\b(?:supplementary\s+|supporting\s+)?(?:fig(?:ure)?s?|tables?|tabs?|exhibits?|charts?)\.?'
NUMITEM=re.compile(ITEM+r'[\s.:#]*'+NUMBER+r'(?:\s*(?:[,;&/–—\-]|and\b|to\b|through\b)\s*'+NUMBER+r')*\b',re.I)
# Names which remain with no number are removed in both views.
WORD=re.compile(ITEM+r'(?=\W|$)',re.I)
SNUM=re.compile(r'\b[Ss]\d+\s+(?:Fig(?:ure)?|Table)s?\.?(?=\W|$)',re.I)
WEB=re.compile(r'(?:https?://|www\.)[^\s]+|\b(?:10\.1371/)?(?:journal\.)?pone\.\d+(?:\.[gt]\d+)?\b',re.I)
ALERT=re.compile(r'(?:\b(?:fig(?:ure)?|tables?|tabs?|chart|exhibit)s?\.?[ \t]*[sS]?\d|\bpone\.\d+|https?://|www\.)',re.I)
def extract(node):
    def rec(x):
        if x.tag in OMIT:return ' '
        sep=' ' if x.tag in {'title','p','break','label'} else ''
        return sep+(x.text or '')+''.join(rec(y)+(y.tail or '') for y in x)+sep
    t=WEB.sub(' ',rec(node))
    for pat in (SNUM,NUMITEM,WORD):t=pat.sub(' ',t)
    t=re.sub(r'[\[\(]\s*(?:(?:see|see also|cf\.?|e\.g\.?|and|to|in|as|[.,:;–—\-])\s*)*[\]\)]',' ',t,flags=re.I)
    t=' '.join(t.split())
    t=re.sub(r'\s+([.,;:!?)\]])',r'\1',t)
    t=re.sub(r'([(\[])\s+',r'\1',t)
    return t.strip()
def diagnostic(t):
    return ' '.join(w for w in re.findall('[a-z]+|[0-9]+',t.lower()) if w not in DISCARD and not w.isdigit())
def verify_design():
    meta,raw=sources()
    comp=report()
    assert comp==read(HERE/'结构独查.json')
    r=read(HERE/'结构筛选/public.json')+read(HERE/'补件筛选/public.json')
    assert len(r)==len(raw) and {x['code']for x in r}==set(raw)
    assert all(x['ok']==(not comp['failed'][x['code']]) for x in r)
    assert comp['develop']==DEV[:2] and comp['hold']==MAIN
    assert [k for k in sorted(raw) if k[0]=='h' and comp['failed'][k]==['caption'] and min(len(words(text(e.find('caption')))) for e in collect(parse(raw[k]))[2])>=2][:3]==[DEV[2]]+SHORT
    return raw
def make_data(k,root,order):
    candidates,allp,objs,win,start=collect(root)
    assert len(win)==24 and sorted(order)==list(range(len(objs)))
    paras=[extract(p) for p in win]
    caps=[extract(objs[i].find('caption')) for i in order]
    report=dict(start=start,all_p=len(allp),window=[candidates.index(p) for p in win],order=order,
                ids=[objs[i].get('id') for i in order])
    visible=dict(p=paras,f=caps)
    mask={key:list(map(diagnostic,val)) for key,val in visible.items()}
    public=dict(n=len(caps),duplicate=sorted(n for n in Counter(caps).values() if n>1),
                flags=[(key,i) for key,val in visible.items() for i,t in enumerate(val) if ALERT.search(t)],
                blank=[(v,key,i) for v,data in enumerate((visible,mask)) for key,val in data.items()for i,t in enumerate(val) if not t])
    return visible,mask,report,public
def dump(path,value,check):
    raw=json.dumps(value,ensure_ascii=False,allow_nan=False,indent=1).encode('utf8')
    if check:assert raw==path.read_bytes(),path
    else:
        with path.open('xb') as f:f.write(raw)
def generate(check):
    raw=verify_design()
    w=HERE/'密封'; dest=HERE/'匿名'; dest2=HERE/'去断口'
    if not check:
        for x in (w,dest,dest2):x.mkdir()
    seen={}
    for k in ALL:
        src=parse(raw[k])
        key=w/(k+'.json')
        if check:
            order=read(key)['order']
        else:
            order=list(range(len(collect(src)[2])))
            secrets.SystemRandom().shuffle(order)
        visible,mask,meta,public=make_data(k,src,order)
        dump(key,meta,check)
        dump(dest/key.name,visible,check)
        dump(dest2/key.name,mask,check)
        seen[k]=public
    dump(HERE/'材料核对.json',seen,check)
    print('prepared',len(seen),'warnings',sum(len(r['flags']) for r in seen.values()),'empty',sum(len(r['blank']) for r in seen.values()))
if __name__=='__main__':
    q=argparse.ArgumentParser()
    modes=q.add_mutually_exclusive_group(required=True)
    modes.add_argument('--make',action='store_true')
    modes.add_argument('--check',action='store_true')
    generate(q.parse_args().check)
