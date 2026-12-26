"""Render article in XML order; both packets refer to the same textual anchors."""
from collections import Counter
from pathlib import Path
from lxml import etree as et
import re
from dispatch import read,sha,R,write
def label(t):return et.QName(t).localname if isinstance(t.tag,str) else ''
def clean(text):return ' '.join(text.split())
def raw(t):
    if t is None:return ''
    tag=label(t)
    if tag in ('','graphic','inline-graphic','media','object-id','tex-math','annotation','annotation-xml','supplementary-material','ref-list','fn-group'):return ''
    if tag=='alternatives':
        for a in ['math','table','textual-form','inline-formula']:
            c=next((u for u in t if label(u)==a),None)
            if c is not None:return raw(c)
    content=t.text or ''
    for i,c in enumerate(t):
        if label(c) in ('fig','table-wrap'):s=''
        else:s=raw(c)
        if tag in ('msup','mover','msubsup') and (i==1 and tag!='msubsup' or i==2):
            s='^('+s+')'
        if tag in ('msub','munder','msubsup') and i==1:s='_('+s+')'
        if tag=='mfrac':s=('(' if i==0 else '/(')+s+')'
        if label(c) in ('p','title','disp-formula','break','label','tr'):s=' '+s+' '
        if label(c) in ('sup','sub') and s and not all(ch=='*' for ch in s):
            s=('^' if label(c)=='sup' else '_')+'('+s+')'
        content+=s+(c.tail or '')
    if tag in ('inline-formula','disp-formula') and not content.strip():return '[formula not available]'
    if tag=='msqrt':return 'sqrt('+content+')'
    return content
def words(t):return clean(raw(t))
def ancestry(t):return {label(x) for x in t.iterancestors()}
def grid(table):
    """Keep spans explicit: index cell by its start column, not by observed row length."""
    rows=[];used=set()
    for ri,tr in enumerate(table.iter('tr'),1):
        c=1;row=[]
        for cell in tr:
            if label(cell) not in ('th','td'):continue
            while (ri,c) in used:c+=1
            w,h=int(cell.get('colspan',1)),int(cell.get('rowspan',1))
            assert w>=1 and h>=1 and w*h<3000
            for y in range(ri,ri+h):
                for x in range(c,c+w):
                    assert (y,x) not in used
                    used.add((y,x))
            row.append([c,w,h,words(cell)])
            c+=w
        rows.append(row)
    return rows
def view(row):
    def cell(col,w,h,v):
        pre=str(col)+('-'+str(col+w-1) if w>1 else '')+('x'+str(h) if h>1 else '')
        return pre+'='+v
    return ' | '.join(cell(*c) for c in row)
def origin(code):
    for d in ['epmc','plos']:
        p=R/d/(code+'.json')
        if p.exists() and read(p)['ok']:
            xml=p.with_suffix('.xml')
            assert sha(xml)==read(p)['sha256']
            return xml
def document(p,main=False):
    tree=et.parse(str(p),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
    root=tree.getroot()
    assert root.tag=='article'
    b=root.find('body')
    if b is None:raise ValueError('missing body')
    if main:
        # Europe PMC sometimes appends these editorial sections inside body.
        for s in list(b):
            if label(s)=='sec' and (s.get('sec-type') in {'ack','ref-list','associated-data'} or
                words(s.find('title')).casefold() in {'data availability','funding statement',
                'acknowledgments','acknowledgements','supporting information','references',
                'associated data','supplementary material','supplementary information'}):
                b.remove(s)
    meta=root.find('.//article-meta')
    doi=words(meta.find('article-id[@pub-id-type="doi"]')).lower()
    blocks={};refs={};tables={};key={};seen=Counter()
    for t in b.iter('table-wrap','fig'):
        if ancestry(t)&{'supplementary-material','ref-list','fn-group','fn'}:continue
        k='T' if label(t)=='table-wrap' else 'F'
        seen[k]+=1
        original=words(t.find('label'))
        printed=re.fullmatch(r'(?:Fig(?:ure)?|Table)\.?\s*(\d+)[.:\s]*',original,re.I)
        if main:
            if not printed or not t.get('id') or t.get('id') in key:
                raise ValueError('figure/table label '+repr((p.name,t.get('id'),original)))
            alias=k+str(int(printed[1]))
            if alias in key.values():raise ValueError(('duplicate label',p.name,alias))
            key[t.get('id')]=alias
        else:
            key[t.get('id')]=k+str(seen[k])
    def emit(k,text):
        assert k not in blocks
        if text:blocks[k]=text
    emit('TITLE',words(meta.find('title-group/article-title')))
    for i,t in enumerate(meta.findall('abstract'),1):emit('A'+str(i),words(t))
    skip={'fn','fn-group','table-wrap','ref-list','fig','supplementary-material','caption','media','table','ack','disp-formula','inline-formula','p'}
    for t in b.iter():
        tag=label(t)
        if tag not in ('p','title','fig','table-wrap','disp-formula','label'):continue
        ancestors=ancestry(t)
        if ancestors & skip:continue
        if tag=='p':
            text=words(t)
            if not text:continue
            seen['P']+=1
            name='P'+str(seen['P'])
            emit(name,text)
            obj=[key.get(y,'?') for c in t.iter('xref') if c.get('ref-type') in ('table','fig') for y in c.get('rid','').split()]
            if obj or re.search(r'\b(?:Tables?|Figs?\.?|Figures?)\s*[1-9]\d*\b',text,re.I):
                refs[name]=obj
        elif tag in ('title','disp-formula','label'):
            if tag=='label' and label(t.getparent())!='sec':continue
            seen['H']+=1
            emit('H'+str(seen['H']),words(t))
        else:
            k=key[t.get('id')]
            caption=clean(words(t.find('label'))+' '+words(t.find('caption')))
            emit(k,caption or '[caption unavailable]')
            if tag=='table-wrap':
                grids=[grid(u) for u in t.iter('table')]
                rows=[r for g in grids for r in g]
                tables[k]=dict(id=t.get('id'),caption=caption,rows=rows,grids=len(grids))
                for i,row in enumerate(rows,1):emit(k+'R'+str(i),view(row))
                foot=t.find('table-wrap-foot')
                if foot is not None:
                    text=clean(' '.join(words(s) for s in foot if label(s) in ('fn','p','label','title')) or ''.join(foot.itertext()))
                    emit(k+'N',text)
    small={k:v for k,v in blocks.items() if k in refs or re.fullmatch(r'[TF]\d+',k)}
    assert all(v==blocks[k] for k,v in small.items())
    related=[t.get('related-article-type') for t in meta.findall('.//related-article')]
    return dict(doi=doi,kind=root.get('article-type'),lang=root.get('{http://www.w3.org/XML/1998/namespace}lang','en'),
          related=related,full=blocks,short=small,refs=refs,tables=tables)
def summary(d):
    prev=set();twice=[];group=[];hits=0
    for k,ids in d['refs'].items():
        text=d['full'][k]
        tset={x for x in ids if x.startswith('T') and d['tables'][x]['rows']}
        hits+=sum(x in tset for x in ids)
        if not tset:continue
        if prev&tset and re.search(r'\d\.\d|%|\b(?:lower|higher|greater|larger|stronger|similar|difference|again|consistent|increase|decrease|significant|respectively|compared|more|less|different|same|positive|negative)\b',text,re.I):
            twice.append(k)
        prev|=tset
        if re.search(r'\b(?:sub[- ]?groups?|groups?|stratif\w*|heterogene\w*|sub[- ]?samples?|split|grouped|quartiles?|tertiles?|quintiles?|by gender|by sex|by age|by region|by sector|female and male|male and female|men and women|women and men|rural and urban|urban and rural|divid(?:e|ed|ing) (?:our |the )?sample)\b',text,re.I):
            group.append(k)
    n=sum(map(len,d['full'].values()))
    reason=('type' if d['kind']!='research-article' or d['lang']!='en' else
        'notice' if any(re.search('retract|concern|correction|erratum',x or '',re.I) for x in d['related']) else
        'length' if n>105000 else 'references' if hits<4 else
        'neither' if not (twice or group) else None)
    return dict(size=n,excerpt=sum(map(len,d['short'].values())),hits=hits,table_count=len(d['tables']),
       both=bool(group and twice),group=group,repeat=twice,rank=0 if group and twice else 1 if group else 2,reason=reason)
if __name__=='__main__':
    for name in ('取材/d20.xml','后三类补取/w01.xml'):
        d=document(R.parent/'同段分工复验'/name)
        print(name,d['doi'],summary(d))
        if 'w01' in name:
            assert '0.831' not in ''.join(v for k,v in d['short'].items() if k[0]=='T')
            tab=[k for k,v in d['full'].items() if '0.831' in v]
            assert len(tab)==2 and tab[0].startswith('T4R') and tab[1] in d['short']
            print(tab,d['full'][tab[0]])
        else:
            t=d['tables']['T14']['rows']
            assert t[0][0][:3]==[1,1,2] and t[1][0][0]==2
            assert 'Bank_High' in d['full']['T16R3']
            print(d['full']['T14R2'],d['full']['T16R3'])
