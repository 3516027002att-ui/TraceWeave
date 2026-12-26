"""Recover the workbook group for every HTML child. Preserve all unaligned candidates."""
from make import read,sha,verify,HERE,TR,generate,parse,Path,json,sys,re,calendar
from decimal import Decimal
from collections import Counter
import argparse
sys.path.insert(0,str(TR))
from check_sheets import table,ZipFile,ET,N,norm,pdf,month_pair
def clean(s):
    t=re.sub(r'\s*\(\d+\)\s*$','',str(s)).lower()
    if t.lower().strip()=='capital goods, except automotive':t='capital goods'
    return re.sub(r"[^a-z0-9]+",' ',t).strip()
def stylebook(p):
    with ZipFile(p) as z:
        root=ET.fromstring(z.read('xl/styles.xml'))
        fonts=[v.find(N+'b') is not None and v.find(N+'b').get('val','1') not in ('0','false') for v in root.find(N+'fonts')]
        return [(fonts[int(x.get('fontId','0'))],float(x.find(N+'alignment').get('indent','0')) if x.find(N+'alignment') is not None else 0) for x in root.find(N+'cellXfs')]
def records(p,tab,ex,pages):
    _,data,styles=table(p,tab);st=stylebook(p)
    item=ex['sheets'][str(tab)]
    assert not item['error'] and item['name']==str(tab) and ex['sha256']==sha(p)
    (year,month),(py,pm)=month_pair(p.stem)
    assert norm(data['A3'])==f"Exhibit {tab}. U.S. {'Exports' if tab==7 else 'Imports'} of Goods by End-Use Category and Commodity"
    assert 'Seasonally Adjusted' in data['A2'] and 'millions of dollars' in data['A4']
    assert (norm(data['B6']),norm(data['C6']),norm(data['D6']),norm(data['D7']))==(calendar.month_name[month],calendar.month_name[pm],'Monthly','Change')
    assert int(data['B7'])==year and str(data['C7']).startswith(str(py))
    if month==12:
        assert norm(data['G6'])=='Annual' and norm(data['G7'])=='Change'
        assert int(data['E7'])==year and int(data['F7'])==year-1
    lines=[int(a[1:]) for a in data if a[0] in 'ABCDEFG' and str(data[a]).strip()]
    assert item['rows'][0][0]<=min(lines) and item['rows'][-1][0]>=max(lines)
    assert [r[0] for r in item['rows']]==list(range(item['rows'][0][0],item['rows'][-1][0]+1))
    parent=None;lst=[];sections=[]
    def fmt(x):return f'{x:,}' if isinstance(x,int) else norm(str(x))
    for i,bold,indent,row in item['rows']:
        assert row==[data.get(k+str(i)) for k in 'ABCDEFG'],(p.name,tab,i,row,[data.get(k+str(i)) for k in 'ABCDEFG'])
        assert (bold,indent)==st[styles['A'+str(i)]],(p.name,tab,i)
        if i<=10 or not row[0] or row[1] is None:continue
        name=norm(row[0]);q=clean(name)
        if bold:parent=name;sections.append(name)
        assert parent
        needle=norm(' '.join(fmt(x) for x in row[:4]))
        pg=[k for k,x in pages.items() if norm(data['A3']) in x and needle in x]
        pg7=[k for k,x in pages.items() if norm(data['A3']) in x and norm(' '.join(fmt(y) for y in row)) in x]
        lst.append(dict(row=i,name=name,group=parent,key=q,parent=bold,D=row[3],G=row[6],page=pg,pageG=pg7))
    assert len(sections)==6,(p.name,tab,sections)
    return lst
def match(x,rows,is_group,annual):
    exact=[r for r in rows if r['key']==clean(x['name']) and r['parent']==is_group]
    c=dict(id=x['id'],name=x['name'],found=[r['row'] for r in exact])
    if len(exact)!=1:return c
    [r]=exact
    z=x['sign']*Decimal(x['amount'])*1000
    def good(v):
        if not isinstance(v,int):return None
        return abs(v-z)<=Decimal('50.5') and (v*x['sign']>=0)
    c.update(r)
    c['printed']=int(z);c['monthly']=good(r['D']);c['scoped']=good(r['G'] if annual else r['D'])
    return c
def main():
    verify(HERE/'分类检验封存.json');verify(HERE/'分类执行前.json');verify(HERE/'分类开发封存.json');verify(HERE/'执行前.json')
    assert sha(HERE/'分类开发/cells.py')==sha(HERE/'分类检验/cells.py')
    ref=read(HERE/'分类开发/dev.json')|read(HERE/'分类检验/hold.json')
    metadata=read(HERE/'groups.json');assert metadata==generate()[0]
    out={};summary=Counter();flags=[]
    for m,e in metadata['months'].items():
        name=m+'.xlsx';dev=m<'2024-07'
        f=TR/('开发附件' if dev else '检验附件')/name
        with pdf.open(f.with_suffix('.pdf')) as archive:
            pages={n:norm(x.get_text()) for n,x in enumerate(archive,1)}
        tables={s:records(f,t,ref[name],pages) for t,s in [(7,'exports'),(8,'imports')]}
        doc=read(TR/'正文'/(m+'.json'))
        year=min([x['id'] for x in doc if re.fullmatch('Annual Summary for [0-9]{4}',x['text'],re.I)]+[len(doc)])
        out[m]=dict(row_counts=[len(ref[name]['sheets'][s]['rows']) for s in ('7','8')],annual_start=year if year<len(doc) else None,groups=[])
        for r in e['groups']:
            s=r['scope'];i=r['parent']['id'];annual=i>=year;where=tables[s]
            a=match(r['parent'],where,True,annual)
            kids=[match(x,where,False,annual) for x in r['children']]
            assert len(kids)>0
            ids={v['group'] for v in kids if 'group' in v}
            whole=all(len(v['found'])==1 for v in kids)
            label=next(iter(ids)) if whole and len(ids)==1 else None
            original=clean(label)==clean(a['name']) if label else None
            record=dict(id=i,heading=r['heading'],scope=s,annual=annual,group=a,children=kids,independent=label,agrees=original)
            out[m]['groups'].append(record)
            if not dev:
                summary['groups']+=1;summary['mapped_'+str(original)]+=1
                summary['children']+=len(kids);summary['annual']+=int(annual)
                summary['opportunities']+=1+len(kids)
                for v in [a]+kids:
                    for test in ('monthly','scoped'):summary[test+'_'+str(v.get(test))]+=1
                    summary['pdf_full']+=int(len(v.get('pageG' if annual else 'page',[]))==1)
            if original!=True or not all(v.get('scoped') and len(v.get('pageG' if annual else 'page',[]))==1 for v in [a]+kids):
                flags.append([m,i,a['name'],label,[[v['id'],v['name'],v.get('scoped'),v.get('pageG' if annual else 'page')] for v in [a]+kids if not v.get('scoped') or len(v.get('pageG' if annual else 'page',[]))!=1]])
        assert e['nested']==len([u for g in out[m]['groups'] for u in g['children']])
    print(dict(summary));print('flags',len(flags),flags[:12])
    return dict(months=out,summary=dict(summary),flags=flags)
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path);a=p.parse_args()
    out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
