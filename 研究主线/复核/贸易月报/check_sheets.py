"""Read Exhibit 1 from raw XML, and locate all three rows independently in the PDF."""
import calendar,json,re,argparse,datetime as dt,posixpath
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from decimal import Decimal
from collections import defaultdict
from pathlib import Path
import pymupdf as pdf
from prepare import HERE,MONTHS,HELD,sha,read,verify,norm
N='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
RID='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
COLS='BCDEFGHIJ'
def table(p,name):
    with ZipFile(p) as z:
        tags=ET.fromstring(z.read('xl/workbook.xml'))
        links={el.get('Id'):el.get('Target') for el in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        sheets={t.get('name'):links[t.get(RID)] for t in tags.iter(N+'sheet')}
        e=sheets[str(name)];f=e.lstrip('/') if e.startswith('/') else posixpath.normpath('xl/'+e)
        ss=[''.join(t.text or '' for t in s.iter(N+'t')) for s in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(N+'si')] if 'xl/sharedStrings.xml' in z.namelist() else []
        data={};style={}
        for c in ET.fromstring(z.read(f)).iter(N+'c'):
            a=c.get('r');v=c.findtext(N+'v');t=c.get('t');style[a]=int(c.get('s','0'))
            if t=='inlineStr':data[a]=''.join(s.text or '' for s in c.iter(N+'t'));continue
            if v is None or not v:continue
            if t=='s':data[a]=ss[int(v)]
            elif t in ('str','e','b'):data[a]=v
            else:
                n=Decimal(v)
                data[a]=int(n) if int(n)==n else float(n)
        return list(sheets),data,style
def month_pair(m):
    y,x=map(int,m.split('-'));return [y,x],[y-int(x==1),(x-2)%12+1]
def parse(data,m):
    assert 'Seasonally Adjusted' in data['A2'] and 'U.S. International Trade in Goods and Services' in data['A3']
    assert 'millions of dollars' in data['A4']
    assert [norm(data[k+'5']) for k in 'BEH']==['Balance','Exports','Imports']
    assert [norm(data[k+'6']) for k in COLS]==['Total','Goods (1)','Services']*3
    marks=sorted([(int(k[1:]),norm(str(x))) for k,x in data.items() if re.fullmatch('A[0-9]+',k)])
    group=None;times=defaultdict(list);original=[]
    for r,s in marks:
        if re.fullmatch('20[0-9]{2}',s):group=int(s)
        if not group:continue
        for i,word in enumerate(calendar.month_name):
            if not i:continue
            if s in [word,word+' (R)']:times[group,i].append(r)
            if s.lower()==word.lower()+' data as published last month:':original.append((i,r+1))
    this,prev=month_pair(m);[c]=times[tuple(this)];[b]=times[tuple(prev)]
    a=next((r for month,r in original if month==prev[1]),None)
    def row(r):
        if r is None:return None
        cells=[data.get(k+str(r)) for k in COLS]
        assert all(isinstance(v,int) for v in cells),(m,r,cells)
        return dict(row=r,values=cells,label=data.get('A'+str(r if r!=a else a-1)))
    return dict(current=row(c),revised=row(b),prior=row(a))
def scan_pdf(path,report):
    with pdf.open(path) as d:
        for pg,page in enumerate(d,1):
            t=norm(page.get_text())
            if not ('Exhibit 1. U.S. International Trade in Goods and Services' in t and 'In millions of dollars.' in t and 'Seasonally Adjusted' in t):continue
            checks={}
            for name,row in report.items():
                if row is None:checks[name]=None;continue
                seq=' '.join([norm(row['label'])]+[f'{v:,}' for v in row['values']])
                checks[name]=t.count(seq)
            if any(x==1 for x in checks.values()):return dict(page=pg,hits=checks)
    return None
def sources(d,months):
    links=read(d/'links.json');target=read(HERE/'附件地址.json')
    assert links=={m+'.'+s:target[m][s] for m in months for s in ('xlsx','pdf')}
    z=defaultdict(list)
    for raw in (d/'requests.jsonl').read_text(encoding='utf8').splitlines():
        x=json.loads(raw);assert links[x['file']]==x['url']
        z[x['file']].append(x)
    for name,rows in z.items():
        assert 1<=len(rows)<=2
        if any(x['status_code']==200 for x in rows):
            v=rows[-1];assert v['status_code']==200 and not v['error'] and v['sha256']==sha(d/name) and v['bytes']==(d/name).stat().st_size
    assert all(any(x['status_code']==200 for x in z[name])==(d/name).is_file() for name in links)
def audit(held):
    verify('核查前.json');verify('正文封存.json')
    result={};prev=None
    for title,months in [('开发附件',MONTHS[:3]),('检验附件',HELD)]:
        if not held and title=='检验附件':break
        verify(title+'封存.json');folder=HERE/title
        sources(folder,months);ex=read(folder/'sheet.json')
        for m in months:
            f=folder/(m+'.xlsx');p=folder/(m+'.pdf')
            o=result[m]={}
            if not f.is_file():o['missing']=True;prev=None;continue
            obj=ex[f.name]
            try:
                labels,data,style=table(f,'1')
                assert labels==obj['sheets'] and obj['sheet']=='1' and not obj['error']
                got={k:v for k,v,_ in obj['cells'] if v!=''}
                assert len(got)==len([1 for k,v,_ in obj['cells'] if v!=''])
                assert got=={k:v for k,v in data.items() if v!=''},(m,len(got),len(data),[k for k,v in data.items() if v!='' and got.get(k)!=v][:8])
                info=parse(data,m);o.update(info)
                o['xml_cells']=len(got)
                o['pdf']=scan_pdf(p,info) if p.is_file() else None
                displayed=o['prior']['values'] if o['prior'] else None
                o['prior_from_previous']=prev
                o['conflicts']=[COLS[i] for i,(x,y) in enumerate(zip(displayed,prev)) if x!=y] if prev and displayed else None
                prev=o['current']['values']
            except (AssertionError,KeyError,ValueError,IndexError) as err:
                o['error']=type(err).__name__+' '+str(err)[:260];prev=None
            print(m,o.get('xml_cells'),o.get('pdf'),o.get('conflicts'),o.get('error'))
    return result
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();p.add_argument('--held',action='store_true');g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=audit(a.held)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
