"""Check the entire item frame by a second XML parser and recompute marker addresses."""
from xml.etree import ElementTree as X
from verify_pool import doc_input,save,Counter
from mask import *
def render(e,mode):
    parts=[];marks=[]
    def walk(x):
        if mode=='p' and x.tag=='xref'and x.get('ref-type')in ('fig','table'):
            parts.append(' [REF] ');marks.append(x);return
        if x.tag in OMIT or mode=='p' and x.tag in EXCLUDED:
            parts.append(' ');return
        sep=' ' if mode=='f'and x.tag in {'title','p','break','label'}else ''
        parts.extend((sep,x.text or ''))
        for y in x:
            walk(y);parts.append(y.tail or '')
        parts.append(sep)
    walk(e)
    z=''.join(parts)
    for pat in (WEB,SNUM,NUMITEM,WORD):z=pat.sub(' ',z)
    if mode=='f':
        z=re.sub(r'[\[(]\s*(?:(?:see|see also|cf\.?|e\.g\.?|and|to|in|as|[.,:;–—\-])\s*)*[\])]',' ',z,flags=re.I)
    z=' '.join(z.split())
    if mode=='f':
        z=re.sub(r'\s+([.,;:!?)\]])',r'\1',z)
        z=re.sub(r'([(\[])\s+',r'\1',z)
    return z.strip(),marks
def risks(t):
    patterns=[r'\b\d+\.[IVX]+\.[a-z]\b',r'\[REF\]\s*[–—-]\s*\[REF\]',r'\[REF\]\s*(?:and|to|through|[,;/–—-])\s*[Ss]?[0-9]+(?:[.][IVX]+)?[a-z]?\b',r'\b(?:tables?|fig(?:ure)?s?)\.?\s*\d']
    return [i for i,r in enumerate(patterns) if re.search(r,t,re.I)]
def check():
    assert __debug__
    verify(HERE/'提议齐备.json');verify(HERE/'逐处计分前.json')
    view,_=doc_input();key=read('answers.json');details=read('地址.json')
    files=sources()[1]
    assert list(key)==list(view)==list(details)==ALL
    stats={};evidence={}
    for doc,a in key.items():
        src=files[doc];body=X.parse(src).find('body')
        parent={child:e for e in body.iter()for child in e}
        def lineage(el):
            while el in parent:
                el=parent[el];yield el.tag
        ps=[];things=[]
        for x in body.iter():
            above=set(lineage(x))
            if x.tag=='p' and parent[x].tag in {'body','sec'} and not above&EXCLUDED:ps.append(x)
            if x.tag in {'fig','table-wrap'}and not above&{'fig','table-wrap','app','app-group','supplementary-material'}:things.append(x)
        m=a['m'];d=details[doc];order=d['order']
        assert sorted(order)==list(range(m))and len(things)==m
        ids=[things[u].get('id')for u in order]
        cf=[render(things[u].find('caption'),'f')[0] for u in order]
        assert ids==d['ids'] and len(set(ids))==m and cf==view[doc]['f']
        assert [j for j,t in enumerate(cf)if risks(t)]==d['caprisk']==[]and d['empty']==[]and all(cf)
        found=[];labels=[];parents=[];lines=[];raw=[];risk={};sites=set()
        for orig,para in enumerate(ps):
            t,ms=render(para,'p')
            if not ms:continue
            p=len(lines);lines.append(t);parents.append(orig)
            if risks(t):risk[str(p)]=risks(t)
            parts=t.split(MARK);assert len(parts)==len(ms)+1
            for j,x in enumerate(ms):
                chars=MARK.join(parts[:j+1])
                names=x.attrib['rid'].split()
                assert len(set(names))==1 and names[0]in ids
                f=ids.index(names[0]);kind=x.attrib['ref-type']
                assert things[order[f]].tag=={'fig':'fig','table':'table-wrap'}[kind]
                n=sum(len(re.findall('[a-zA-Z0-9]+',u))for u in parts[:j+1])
                found.append(dict(p=p,j=f,kind=kind,at=n,risk=str(p)in risk))
                labels.append(dict(target=[names[0]],label=''.join(x.itertext()),char=len(chars)))
                sites.add(x)
            raw.append(dict(p=p,orig=orig,text=''.join(para.itertext()),visible=t,targets=[x.get('rid')for x in ms]))
        assert parents==d['parents'] and lines==view[doc]['p'],doc
        assert labels==d['labels'] and found==a['slots'],doc
        exc=Counter()
        for x in body.iter('xref'):
            if x.get('ref-type')not in ('fig','table') or x in sites:continue
            anc=list(lineage(x))
            why=next((v for v in anc if v in EXCLUDED|OMIT),None)
            if not why:
                assert 'p'not in anc or anc[anc.index('p')+1]not in {'sec','body'}
                why='other_parent'
            exc[why]+=1
        assert len(sites)+sum(exc.values())==sum(x.get('ref-type')in ('fig','table')for x in body.iter('xref'))
        stats[doc]=dict(file=str(src.relative_to(PRE)).replace('\\','/'),sha=sha(src),paragraphs=len(lines),sites=len(sites),objects=m,risk=risk,excluded=dict(exc))
        evidence[doc]=dict(paragraphs=raw,objects=[dict(id=ids[j],caption=cf[j],label=''.join(things[u].find('label').itertext())if things[u].find('label')is not None else '')for j,u in enumerate(order)])
    print([sum(r[t]for r in stats.values())for t in ['paragraphs','sites','objects']],sum(len(r['risk'])for r in stats.values()),sum(sum(r['excluded'].values())for r in stats.values()))
    save('原件逐处.json',evidence);save('原件范围.json',stats)
if __name__=='__main__':check()
