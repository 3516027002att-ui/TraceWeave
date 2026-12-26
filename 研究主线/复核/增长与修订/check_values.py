"""Check the published values independently of workbook parsing via openpyxl.
Data are in hundredths of a percentage point (table 2), tenths of a percent (table 1).
"""
from collections import Counter
from decimal import Decimal as D
from zipfile import ZipFile
from pathlib import Path
import argparse,sys,re,json,math,xml.etree.ElementTree as E
import pymupdf as pdf
from text_method import HERE,verify,read,NEW
from links import sha
ROOT=HERE/'表格'
SRC=HERE/'补件'
N='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
TAGS=['GDP','PCE','I','X','M','G']
ORDS=[[1,2,7,16,19,22],[1,2,26,44,47,50]]
NAMES=['Gross domestic product','Personal consumption expenditures','Gross private domestic investment','Exports','Imports','Government consumption expenditures and gross investment']
TITLES=['Real Gross Domestic Product and Related Measures: Percent Change from Preceding Period','Contributions to Percent Change in Real Gross Domestic Product']
def text(x):return ' '.join(str(x).split())
def fixed(x,unit):
    q=D(str(x))*unit
    assert abs(q-round(q))<D('0.000001'),(q,x,unit)
    return int(round(q))
def xml(path,entry):
    key=path.stem
    assert sha(path)==entry['sha256'] and not entry['error']
    with ZipFile(path) as z:
        def tab(x):return E.fromstring(z.read('xl/'+x+'.xml'))
        sheets=[v.get('name') for v in tab('workbook').iter(N+'sheet')]
        assert sheets[:3]==['Contents','Table 1','Table 2']
        ss=[''.join(j.text or '' for j in i.iter(N+'t')) for i in tab('sharedStrings').findall(N+'si')]
        def sheet(x):
            d={}
            for c in tab(f'worksheets/sheet{x}').iter(N+'c'):
                if c.get('t')=='inlineStr':
                    d[c.get('r')]=''.join(a.text or '' for a in c.iter(N+'t'))
                    continue
                v=c.findtext(N+'v')
                if v is None or v=='':continue
                d[c.get('r')]=ss[int(v)] if c.get('t')=='s' else D(v)
            return d
        date=sheet(1)['C1']
        output=[];details=[];counts=Counter()
        for t in (0,1):
            data=sheet(t+2)
            table=entry['tables'][t]
            assert data['A1']==table['title']==f'Table {t+1}. '+TITLES[t]
            assert data['U2']=='Seasonally adjusted at annual rates'
            assert int(data['U3'])==int(key[:4]) and data['U4'].split()[0]==key[4:6]
            assert data['T4'].split()[0]=='Q'+str((int(key[5])-2)%4+1)
            assert table['column']=='U' and table['sheet']==sheets[t+1]
            first,last=5,[49,66][t]
            assert [r[0] for r in table['rows']]==list(range(first,last+1))
            info={}
            for row,linelabel,name,val in table['rows']:
                a,b,q=(data.get(tag+str(row)) for tag in 'ABU')
                if b is None and isinstance(a,str):a,b=None,a
                assert (str(int(a)) if a is not None else '')==linelabel,(key,row,a,linelabel)
                assert text(b)==text(name),(key,row,b,name)
                if isinstance(q,D):
                    assert isinstance(val,(int,float)) and abs(q-D(str(val)))<D('0.0000001'),(key,row,q,val)
                    counts['numbers']+=1
                else:
                    assert q==val,(key,row,q,val)
                    counts['blank' if q is None else 'text']+=1
                if a is not None:
                    i=int(a);assert i not in info
                    info[i]=(b,q,row)
            values={};allrows={}
            for line in sorted(info):
                name,q,row=info[line]
                if isinstance(q,D):allrows[str(line)]=fixed(q,10 if t==0 or line==1 else 100)
            for tag,line,label in zip(TAGS,ORDS[t],NAMES,strict=True):
                b,q,row=info[line]
                assert (b==label or (tag=='GDP' and b==label+' (GDP)')),(key,b)
                values[tag]=allrows[str(line)]
            output.append(values);details.append(allrows)
        assert output[0]['GDP']==output[1]['GDP']
        gap=10*output[0]['GDP']-sum(output[1][k] for k in TAGS[1:])
        assert abs(gap)<=7,(key,gap)
    return dict(date=date,totals=output,items=details,counts=dict(counts),rounding=gap)
def extract_pdf(p,fp,t,scope):
    words=p.get_text('words')
    date=text(p.get_text(sort=True))[:100]
    assert scope['date'] in date,(date,scope['date'])
    right=[u for u in words if u[0]>535 and u[4]=='Line']
    assert len(right)==1,(fp,t,right)
    x=right[0][0]
    q=[u for u in words if re.fullmatch('Q[1-4]',u[4]) and u[1]<140]
    assert max(q,key=lambda u:u[0])[4]==fp.stem[4:6]
    labels=sorted([u for u in words if u[0]>x-0.1 and u[4].isdigit() and u[1]>max(a[1] for a in q)+2],key=lambda u:u[1])
    want=43 if t==0 else 60
    assert [u[4] for u in labels]==[str(i+1) for i in range(want)],(fp,t,x,[u[4] for u in labels])
    got=0;raw={}
    for i,u in enumerate(labels,1):
        if str(i) not in scope['items'][t]:continue
        # In Table 2 the right-side label of line 15 sits about 1.8 pt above
        # its left-side duplicate. Require both to identify the same row.
        left=[w for w in words if w[0]<54 and w[4]==u[4] and abs(w[1]-u[1])<13]
        assert len(left)==1,(fp,t,i,left)
        # A wrapped label starts one baseline above the numbers. Select the
        # right number row; only the 1.8 pt offset uses the left number row.
        y=left[0][1] if t==1 and i==15 else u[1]
        line=sorted([w for w in words if abs(w[1]-y)<=1.6 and w[0]<x and w[0]>x-47],key=lambda w:w[0])
        assert line,(fp,t,i)
        assert abs(line[-1][2]-x)<9,(fp,t,i,line[-1],x)
        v=line[-1][4].replace('−','-').replace('–','-')
        b=fixed(v,10 if t==0 or i==1 else 100)
        assert b==scope['items'][t][str(i)],(fp,t,i,line,b,scope['items'][t][str(i)])
        got+=1
        if i in ORDS[t]:raw[str(i)]=v
    return dict(page=p.number+1,numbers=got,printed=raw)

def check_pdf(key,record):
    f=SRC/(key+'.pdf')
    out=[]
    with pdf.open(f) as doc:
        pages=[text(p.get_text(sort=True)) for p in doc]
        for t in (0,1):
            header=f'Table {t+1}. '+TITLES[t]+' Seasonally adjusted at annual rates'
            hits=[i for i,s in enumerate(pages) if header in s[:230] and 'Personal consumption expenditures' in s]
            assert len(hits)==1,(f,t,hits)
            out.append(extract_pdf(doc[hits[0]],f,t,record))
    return out
def sign(v,error):return int(v>error)-int(v< -error)
def compare(a,b):
    result={}
    for k in TAGS[1:]:
        u,v=a['totals'][0][k],b['totals'][0][k]
        x,y=a['totals'][1][k],b['totals'][1][k]
        result[k]=dict(old=[u,x],new=[v,y],diff=[v-u,y-x],
            own=dict(growth=sign(v,.5),revision=sign(v-u,1)),
            effect=dict(growth=sign(y,.5),revision=sign(y-x,1)))
    return result
def main():
    verify('数值前封存.json');verify('工作簿封存.json');verify('原件封存.json')
    cards=read(ROOT/'cells.json');index=read(SRC/'index.json')
    links=read(ROOT/'links.json');assert links==read(HERE/'工作簿链接.json') and len(cards)==12
    out={};counts=Counter()
    for q in NEW:
        d=out[q]={}
        for step in ['2','3']:
            key=q+'_'+step;name=key+'.xlsx'
            assert links[name] in index[key]['xlsx']
            v=d[step]=xml(ROOT/name,cards[name]);v['pdf']=check_pdf(key,v)
            assert v['counts']['numbers']==sum(row['numbers'] for row in v['pdf'])
            counts.update(v['counts'])
        d['checks']=compare(d['2'],d['3'])
        print(q,[(k,u['effect']['growth'],u['effect']['revision']) for k,u in d['checks'].items()])
    print(counts)
    return dict(quarters=out,counts=dict(counts))
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
