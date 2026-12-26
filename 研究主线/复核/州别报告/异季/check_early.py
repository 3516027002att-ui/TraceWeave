"""Same-vintage check. Split out the period with 21 rather than 23 industries."""
from check_quarters import HERE,read,sha,verify_manifest,F,intervals,norm,N,TAGS,WORDS,ET,ZipFile,BeautifulSoup
from check_joint import names_in,counts,peak,strict_count
from collections import Counter
import unicodedata,sys,re,json,argparse
from pathlib import Path
from urllib.parse import urljoin
DC='District of Columbia'
READ=HERE/'早年首读'
BOOK=HERE/'早年取表'
STATES=read(HERE.parent/'表格核对.json')['states']
def idx(text):
    s=text.lower().removeprefix('the ').replace('healthcare','health care')
    assert sum(s[:4].lower()==v.lower() for v in TAGS)==1,s[:40]
    return TAGS.index(s[:4].capitalize())

def at_least_one(q,doc):
    data=[]
    for i,x in enumerate(doc,1):
        if x.startswith(('Annual GDP','GDP by State, Annual')) or x in ('Personal income','Quarterly personal income'):break
        for match in re.finditer(r'leading contributor to (?:the )?(moderating decreases|decreases?|increases?|growth) in ([^.]*(?:\.\d+ [^.]*)?)',x):
            op=match[1];tail=match[2]
            # A decimal in the percentage before "other" may not end a sentence.
            if 'and in ' in x[match.start():] and 'other state' in x[match.start():]:
                tail=x[match.start(2):].split('. ')[0]
            a=re.match(r'(\w+) states\b',tail)
            b=re.search(r'and in (\w+) other states?\b',tail)
            if (not a or a[1] in ('several','many')) and not b:continue
            u=(b or a)[1];n=int(u) if u.isdigit() else WORDS.index(u)
            names=names_in(tail,STATES)
            if b:assert len(names)==1
            data.append(dict(q=q,line=i,source=x,phrase=match[0],n=n+int(bool(b)),named=names,idx=idx(x),
                        kind='moderate' if 'moderating' in op else 'minus' if 'decrease' in op else 'plus',
                        dc=DC in tail,extra=bool(b)))
    return data

def source():
    verify_manifest(HERE/'早年读表前.json')
    rows=[];allr=read(READ/'index.json')
    assert [r['quarter'] for r in allr]==[f'{y}Q{t}' for y in range(2019,2023) for t in range(1,5)]
    links=read(HERE/'早年附件.json')
    for r in allr:
        q=r['quarter'];fp=READ/'raw/releases'/(q+'.html')
        assert sha(fp)==r['sha256'] and not r['error']
        page=BeautifulSoup(fp.read_bytes(),'html.parser')
        [body]=page.select('article .release-body .field--name-body')
        s=[y for p in body.select('p,li,h3,h4') if (y:=norm(p.get_text(' ',strip=True)))]
        assert s==r['body'],(q,len(s),len(r['body']))
        url=links[q+'.xlsx']
        assert url in r['xlsx'] and url in {urljoin(r['url'],a['href']) for a in page.select('a[href]')}
        rows+=at_least_one(q,s)
    main=[r for r in rows if r['kind']!='moderate']
    assert [r['n'] for r in main]==[29,17,18,8,26,16,5,25,7,24,6,16,13,5,6,8,10,11,2,3,14,5,15,10],[(r['q'],r['n']) for r in main]
    assert len(rows)==25 and sum(r['extra'] for r in rows)==3
    return allr,rows

def xmlbook(fp,q):
    with ZipFile(fp) as z:
        def xml(addr):return ET.fromstring(z.read('xl/'+addr+'.xml'))
        sheets=[e.attrib['name'].strip() for e in xml('workbook').iter(N+'sheet')]
        assert sheets[0]=='Table 1' and all(x.startswith('Table 2') for x in sheets[1:3])
        ss=[norm(''.join(t.text or '' for t in x.iter(N+'t'))) for x in xml('sharedStrings').findall(N+'si')]
        def sheet(k):
            out={}
            for x in xml('worksheets/sheet'+str(k)).iter(N+'c'):
                a=x.findtext(N+'v')
                if a is not None and a!='':
                    v=ss[int(a)] if x.get('t')=='s' else F(a)
                    if v!='':out[x.get('r')]=v
            return out
        g,l,r=map(sheet,(1,2,3))
    assert 'Gross Domestic Product' in g['A1']
    for u in [l,r]:
        assert 'Real Gross Domestic Product' in u['A1'] and q.replace('Q',':Q') in u['A1'],(q,u['A1'])
        assert any('annual rate' in v.lower() for v in u.values() if isinstance(v,str))
    def addr(u):
        a={v:k[1:] for k,v in u.items() if k[0]=='A' and v in STATES+[DC]}
        assert len(a)==51,(q,set(STATES+[DC])-a.keys())
        return a
    ga,la,ra=map(addr,(g,l,r))
    assert la==ra
    if q<'2022Q2':
        [rank]=[k[0] for k,v in g.items() if isinstance(v,str) and v.startswith('Rank') and q.replace('Q',':Q') in v]
        pct=chr(ord(rank)-1)
        assert g[pct+'4'].startswith(q[-2:])
        assert 'Percent Change' in g['A1'] and 'Real' in g['A1']
        now=prev=None
    else:
        cols=[x[0] for x,v in g.items() if len(x)==2 and x[-1]=='6' and isinstance(v,str) and v.startswith(q[-2:])]
        assert len(cols)==4 and any('chained' in s for s in g.values() if isinstance(s,str))
        now,pct=cols[-2:]
        rank=chr(ord(pct)+1);prev=chr(ord(now)-1)
        assert g[prev+'6'].startswith('Q'+str((int(q[-1])-2)%4+1)) and 'Rank' in g[rank+'6']
    size=23 if 'M'+la[DC] in r else 21
    addresses=[(s,k) for s,cs in [(l,'CDEFGHIJKLM'),(r,'BCDEFGHIJKLM' if size==23 else 'BCDEFGHIJK')] for k in cs]
    head=[s[k+'5'] if isinstance(s.get(k+'5'),str) else s[k+'4'] for s,k in addresses]
    assert [v[:4] for v in head]==(TAGS if size==23 else TAGS[:20]+['Gove']),(q,head)
    states={}
    for n in STATES+[DC]:
        a,b=ga[n],la[n]
        y=g[pct+a]
        assert abs(y-l['B'+b])<F(1,10000),(q,n)
        points=[s[k+b] for s,k in addresses]
        assert all(isinstance(v,F) and abs(v*100-round(v*100))<F(1,10000) for v in points)
        vals=[round(v*100) for v in points]
        assert abs(sum(vals)-100*y)<=F(len(vals)+10,2),(q,n)
        rv=g.get(rank+a)
        assert (n==DC)==(not isinstance(rv,F)),(q,n,rv)
        prevval=curval=None
        if now:
            prevval=int(g[prev+a]);curval=int(g[now+a])
            lo,_,hi=intervals(F(prevval),F(curval))
            assert max(lo,y-F(1,20))<=min(hi,y+F(1,20))
            sign=1 if lo>0 else -1 if hi<0 else 0
        else:sign=None
        states[n]=dict(rows=[int(a),int(b)],percent=round(float(y),1),points=vals,previous=prevval,current=curval,
                       sign=sign,rank=None if n==DC else int(rv))
    district=states.pop(DC)
    assert sorted(s['rank'] for s in states.values())==list(range(1,51))
    return dict(sha256=sha(fp),titles=[g['A1'],l['A1'],r['A1']],addresses=[prev,now,pct,rank],head=head,
                size=size,states=states,district=district)

def compare(f,other):
    errors=[]
    for q,v in f.items():
        entry=other[q+'.xlsx'];assert entry['sha256']==v['sha256']
        old=entry['states']
        for n,row in {**v['states'],DC:v['district']}.items():
            a=old.get(n,{})
            for key in ('previous','current','percent','points'):
                t=a.get(key)
                if key=='percent' and t is not None:t=round(float(t),1)
                if key=='points' and t is not None:t=[round(100*float(x)) for x in t]
                if t!=row[key]:errors.append([q,n,key,t,row[key]])
        if entry['error']:print('flag',q,str(entry['error'])[:120])
    return errors

def report(folder,go):
    allr,rows=source()
    tables={}
    for x in allr:
        q=x['quarter'];tab=tables[q]=xmlbook(folder/(q+'.xlsx'),q)
        print(q,tab['size'],sum(1 for v in tab['states'].values() if v['percent']==0))
    errors=[]
    if go:
        verify_manifest(HERE/'早年原表封存.json')
        errors=compare(tables,read(BOOK/'cells.json'))
    blocks={};out={}
    for r in rows:
        q=r['q'];f=tables[q];j=r['idx'];sg=-1 if r['kind']=='minus' else 1
        limit=['all','shown+','shown-']+(['level+','level-'] if f['addresses'][0] else [])
        if r['kind']!='moderate':limit.append('rule')
        key='rule' if r['kind']!='moderate' else 'shown-'
        seq={k:[len(strict_count(f,j,sg,k,t)) for t in (False,True)] for k in limit}
        chosen=strict_count(f,j,sg,key,False)
        r.update(sets=seq,members=chosen,district_leads=peak(f['district'],sg)==(j,),size=f['size'],
                 missing=[n for n in r['named'] if n not in chosen])
        print(q,r['line'],r['kind'],r['n'],r['sets'][key],r['missing'],r['dc'],r['district_leads'])
        if r['kind']!='moderate':blocks.setdefault((q,sg),[]).append(r)
    for (q,sg),group in blocks.items():
        k=q+('+' if sg>0 else '-')
        out[k]=counts(tables[q],sg,group,'rule')
    for size in (21,23):
        for sign in ('plus','minus'):
            s=[r for r in rows if r['size']==size and r['kind']==sign]
            print(size,sign,len(s),[(t,sum(r['sets'][t][0]==r['n'] for r in s if t in r['sets'])) for t in ('all','shown+','shown-','rule')])
    print('differences',len(errors),str(errors[:1])[:170])
    return dict(frames=tables,claims=rows,joint=out,compare=errors)

if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path,nargs='?',default=BOOK)
    g=p.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=report(a.folder,bool(a.out or a.check))
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1,allow_nan=False)
    if a.check:assert out==read(a.check)
