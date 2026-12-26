"""Read the released worksheet XML directly. No re-estimation from a current series."""
from pathlib import Path
from itertools import product
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from fractions import Fraction as F
import re,json,sys,argparse
from collections import Counter
from bs4 import BeautifulSoup
from urllib.parse import urljoin
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare_bea import sha,norm,SHEET
from check_sheet import intervals
N='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
TAGS='Agri Mini Util Cons Dura Nond Whol Reta Tran Info Fina Real Prof Mana Admi Educ Heal Arts Acco Othe Fede Mili Stat'.split()
Q='2024Q3'
ORDER=['2023Q1','2023Q2','2023Q3','2023Q4','2024Q1','2024Q2',Q,'2024Q4','2025Q1']
WORDS='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
READ=HERE/'首读'


def read(p):return json.loads(p.read_bytes())


def verify_manifest(p):
    for n,h in read(p)['files'].items():assert sha(p.parent/n)==h,n


def parse_book(f,q):
    with ZipFile(f) as z:
        def xml(key):return ET.fromstring(z.read('xl/'+key+'.xml'))
        names=[n.attrib['name'].strip() for n in xml('workbook').findall('.//'+N+'sheet')]
        assert names[:3]==['Table 1','Table 2','Table 2 continued']
        ss=[''.join(v.text or '' for v in x.iter(N+'t')) for x in xml('sharedStrings').findall(N+'si')]
        def sheet(i):
            seq={}
            for cell in xml(f'worksheets/sheet{i}').iter(N+'c'):
                u=cell.findtext(N+'v')
                if u is None or u=='':continue
                a=cell.attrib['r']
                seq[a]=norm(ss[int(u)]) if cell.attrib.get('t')=='s' else F(u)
            return seq
        g,left,right=map(sheet,(1,2,3))
    assert 'Gross Domestic Product by State' in g['A1']
    for s in (left,right):
        assert 'Real Gross Domestic Product' in s['A1'] and q.replace('Q',':Q') in s['A1'],s['A1']
    headers=[s.get(c+'5') or s[c+'4'] for s,cs in [(left,'CDEFGHIJKLM'),(right,'BCDEFGHIJKLM')] for c in cs]
    assert [h[:4] for h in headers]==TAGS,headers
    cols=[k[0] for k,v in g.items() if k.endswith('6') and len(k)==2 and isinstance(v,str) and v.startswith(q[-2:])]
    assert len(cols)==4 and 'chained' in ' '.join(str(g.get(c+'3','')) for c in 'HIJK')
    now,pct=cols[-2:]
    prev=chr(ord(now)-1)
    rank=chr(ord(pct)+1)
    assert g[prev+'6'].startswith('Q'+str((int(q[-1])-2)%4+1)) and 'Rank' in g[rank+'6']
    data={}
    for j in range(7,67):
        id=str(j);i=str(j-1)
        n=g['A'+id]
        assert n==left['A'+i]==right['A'+i],(n,j)
        if type(g.get(rank+id))!=F:continue
        y=g[pct+id]
        assert y==left['B'+i]
        a,b=g[prev+id],g[now+id]
        l,_,h=intervals(a,b)
        assert max(l,y-F(1,20))<=min(h,y+F(1,20)),(q,n)
        u=[s[c+i] for s,cs in [(left,'CDEFGHIJKLM'),(right,'BCDEFGHIJKLM')] for c in cs]
        assert len(u)==23 and all(abs(x*100-round(x*100))<F(1,10000) for x in u)
        hpt=[round(x*100) for x in u]
        assert abs(100*y-sum(hpt))<=F(33,2)
        data[n]=dict(row=j,rank=int(g[rank+id]),previous=int(a),current=int(b),percent=float(y),points=hpt,
                     sign=1 if l>0 else -1 if h<0 else 0)
    assert len(data)==50 and sorted(v['rank'] for v in data.values())==list(range(1,51))
    return dict(sha=sha(f),columns=[prev,now,pct,rank],head=headers,states=data)


def quotes():
    ix=read(READ/'index.json');claims=read(READ/'claims.json')
    assert len(ix)==14 and len({e['quarter'] for e in ix})==14
    output={};warnings=[]
    for r in ix:
        q=r['quarter']
        if r['error']:
            assert q=='2026Q3'
            continue
        f=READ/(q+'.html')
        assert sha(f)==r['sha256']
        soup=BeautifulSoup(f.read_bytes(),'html.parser')
        [sec]=soup.select('article .release-body .field--name-body')
        lines=[s for p in sec.select('p,li,h3,h4') if (s:=norm(p.get_text(' ',strip=True)))]
        assert lines==r['body'],q
        if q in ORDER:
            links={urljoin(r['url'],a['href']) for a in soup.select('a[href]')}
            assert len(r['xlsx'])==1 and r['xlsx'][0] in links
        output[q]=lines
    for r in claims:
        if r['quote'] not in output[r['quarter']][r['paragraph']-1]:warnings.append([r['quarter'],r['paragraph'],r['quote']])
    output[Q]=[u['s'] for u in read(HERE.parent/'article.json')[1:]]
    rows=[]
    pattern=r'leading (contributor to (?:growth|(?:the )?decreases?)|offset to growth) in (\w+) states\b'
    for q,doc in output.items():
        # Stop before annual paragraph, income or national/state layout change.
        if q>'2025Q3':continue
        for i,s in enumerate(doc,1):
            if q.endswith('Q4') and (s.startswith('In '+q[:4]+', real GDP') or s.lower().startswith('real gdp, year')):break
            if s.lower().startswith('personal income') and i>4:break
            for m in re.finditer(pattern,s):
                a=m[2]
                t=int(a) if a.isdigit() else WORDS.index(a)
                tag=next((k for k in TAGS if s.startswith(k)),None)
                assert tag is not None,(q,i,s)
                kind=('minus' if 'decrease' in m[1] else 'offset' if 'offset' in m[1] else 'plus')
                docs=[c for c in claims if c['quarter']==q and c['paragraph']==i and c['count']==t and c['scope']=='季度' and m[0] in c['quote']]
                if q!=Q:assert len(docs)==1 and docs[0]['industry'].startswith(tag),(q,i,s,docs)
                rows.append(dict(q=q,line=i,phrase=m[0],tag=tag,target=t,kind=kind))
    return rows,warnings


def bounds(info,tag,kind,criterion,merge):
    j=TAGS.index(tag)
    sign=1 if kind=='plus' else -1
    groups=[[i] for i in range(23)]
    if 'G' in merge:groups=groups[:20]+[[20,21,22]]
    if 'M' in merge:groups=groups[:4]+[[4,5]]+groups[6:]
    if not [j] in groups:return None
    by={'certain':[],'as_printed':[],'possible':[]}
    for n,v in info['states'].items():
        p=v['points']
        a=sign*p[j]
        other=[(sign*sum(p[k] for k in h),len(h)) for h in groups if h!=[j]]
        l=(max(2*x+u for x,u in other)<2*a-1) and a>0
        h=(max(2*x-u for x,u in other)<=2*a+1) and a>=0
        actual=max(x for x,u in other)<=a and a>0
        # The leading offset can be negative in a state with rising GDP.
        growth_dir=-1 if kind=='minus' else 1
        if criterion.startswith('opposite_'):growth_dir=-growth_dir
        good=v['sign']*growth_dir if criterion.endswith('level') else v['percent']*growth_dir if criterion.endswith('shown') else 1
        if l and good>0:by['certain'].append(n)
        if actual and good>0:by['as_printed'].append(n)
        if h and (good>0 or good==0 and criterion.endswith('level')):by['possible'].append(n)
    assert set(by['certain'])<=set(by['as_printed'])<=set(by['possible'])
    return dict(counts=list(map(len,by.values())),members=by)


def build(src,dev,compare):
    verify_manifest(HERE/'首读封存.json')
    rows,warn=quotes()
    print('unmatched',warn[:3],len(warn))
    data={q:parse_book(dev/SHEET if q==Q else src/(q+'.xlsx'),q) for q in ORDER}
    if compare:
        verify_manifest(HERE/'取表封存.json')
        verify_manifest(HERE/'附件封存.json')
        second=read(HERE/'取表/cells.json')
        links=read(HERE/'取表/links.json')
        versions={r['quarter']:r for r in read(READ/'index.json')}
        assert set(second)==set(links) and len(links)==10
        for name,url in links.items():
            assert url in versions[name[:6]][name.split('.')[1]]
            assert second[name]['error'] is None and sha(src/name)==second[name]['sha256']
            if name.endswith('xlsx'):assert len(second[name]['states'])==50
    errors=[]
    for q,d in data.items():
        a=d['states']
        assert a.keys()==data[Q]['states'].keys()
        if compare and q!=Q:
            other=second[q+'.xlsx']
            assert other['sha256']==d['sha']
            for n,v in a.items():
                row=other['states'].get(n,{})
                for field in ['previous','current','percent','points']:
                    obs=row.get(field)
                    if obs and field=='points':obs=[round(float(x)*100) for x in obs]
                    if obs!=v[field]:errors.append([q,n,field,obs,v[field]])
        d['signs']=[sum(v['sign']==i for v in a.values()) for i in (1,0,-1)]
        d['zero']=[n for n,v in a.items() if not v['percent']]
        d['headline']=[c['count'] for c in read(READ/'claims.json') if c['scope']=='季度' and c['kind'] in ('总量增长','总量下降') and c['quarter']==q] if q!=Q else [46]
        print(q,d['signs'],d['zero'],d['headline'])
    for r in rows:
        q=r['q']
        if q not in ORDER:continue
        modes=['all','level','shown']+(['opposite_level','opposite_shown'] if r['kind']=='offset' else [])
        r['conditions']={g:{t:bounds(data[q],r['tag'],r['kind'],t,g) for t in modes} for g in ('original','G','M','GM')}
        print(q,r['kind'],r['tag'],r['target'],*[v['counts'] for v in r['conditions']['original'].values()])
    print('differences',len(errors),errors[:2])
    return dict(frames=data,claims=rows,quote_warnings=warn,second_errors=errors)


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);a.add_argument('dev',type=Path)
    g=a.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args();out=build(args.folder,args.dev,bool(args.out or args.check))
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if args.check:assert read(args.check)==out
