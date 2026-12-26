"""Recheck a public PLOS city workbook in memory. No model or answer files."""
import re,json,hashlib,io,sys,zipfile,math,collections,itertools
from pathlib import Path
from decimal import Decimal as D
from xml.etree import ElementTree as ET
from urllib.request import Request,urlopen
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parent
URL='https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0308503.s001'
DIGEST='bd682721c2ec23ee09a8f0bc4fbfb5c30e34e54c3989387ad31458eefecbb14c'
def sha(b):return hashlib.sha256(b).hexdigest()
def tx(x):return ' '.join(''.join(x.itertext()).split())
def qname(x):return x.tag.split('}')[-1]
def public_data():
    with urlopen(Request(URL,headers={'User-Agent':'ResearchEvidence/1.0 (published table cross-check)'}),timeout=23) as res:
        host=urlparse(res.geturl()).hostname
        b=res.read(1024*1024+1)
    assert len(b)==21485 and sha(b)==DIGEST
    data={}
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        assert sum(t.file_size for t in z.infolist())<2**20
        tree=lambda key:ET.fromstring(z.read('xl/'+key+'.xml'))
        sheets=tree('workbook').findall('./{*}sheets/{*}sheet')
        rel={e.get('Id'):e.get('Target') for e in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        strings=[tx(s) for s in tree('sharedStrings').findall('{*}si')]
        colkeys='ABCDEFGHIJKLMNOPQ'
        headers=None
        for ix,sh in enumerate(sheets):
            k=sh.get('name')
            key=sh.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
            path=rel[key]
            assert path=='worksheets/sheet%d.xml'%(ix+1)
            s=ET.fromstring(z.read('xl/'+path))
            rs=s.findall('./{*}sheetData/{*}row')
            assert len(rs)==14
            vals={}
            for n,r in enumerate(rs,1):
                cs=r.findall('{*}c')
                assert [c.get('r')for c in cs]==[letter+str(n)for letter in colkeys]
                assert all(c.find('{*}f')is None for c in cs)
                vs=[c.find('{*}v').text for c in cs]
                if n==1:
                    assert all(c.get('t')=='s' for c in cs)
                    names=[strings[int(v)]for v in vs]
                    if headers is None:headers=names
                    assert headers==names and names[0]=='Year'
                    assert [int(re.search(r'\(X(\d+)\)',u)[1]) for u in names[1:]]==list(range(1,17))
                else:
                    assert all(c.get('t','n')=='n' for c in cs)
                    assert int(vs[0])==2006+n
                    vals[int(vs[0])]=[D(x)for x in vs[1:]]
            data[k]=vals
    return dict(url=URL,host=host,digest=DIGEST,size=len(b),sheets=list(data),names=headers),data
def run():
    src=json.loads((ROOT/'原件范围.json').read_bytes())['u18']
    data=(ROOT/src['path']).read_bytes()
    assert sha(data)==src['sha']
    doc=ET.fromstring(data);body=doc.find('body')
    assert doc.find('front/article-meta/article-id[@pub-id-type="doi"]').text=='10.1371/journal.pone.0308503'
    assert body.find('.//supplementary-material[@id="pone.0308503.s001"]') is not None
    paras=body.findall('.//p')
    report,=[q for q in paras if tx(q).startswith('Table 7 shows that in 2008')]
    p0,=[q for q in paras if tx(q).startswith('Pressure subsystem:')]
    p1,=[q for q in paras if tx(q).startswith('Response subsystem:')]
    assert 'by 2020, the two single indicators have evolved into “surplus bearing”' in tx(p0)
    assert 'shifting from “serious overload” to “Surplus bearing”' in tx(p1)
    assert [x.get('rid')for x in report.findall('.//xref')if x.get('ref-type')=='table']==['pone.0308503.t007']
    quoted=re.search(r'in 2008, the water consumption per CNY 10,000 GDP of (.*?) were respectively (.*?)\, and the single indicators',tx(report))
    assert quoted
    cities=quoted[1].replace('and ','').split(', ')
    numbers=[int(n) for n in re.findall(r'(\d+)\s*m3',quoted[2])]
    assert len(cities)==len(numbers)==5
    def tab(k):
        el=body.find('.//table-wrap[@id="pone.0308503.t%03d"]'%k)
        return [[tx(c) for c in r if qname(c) in ('td','th')] for r in el.findall('.//tr')]
    t1,t2,t3,t4,t5,t7=map(tab,[1,2,3,4,5,7])
    assert all('(X%d)'%i in ' '.join(r) for i,r in enumerate(t1[1:],1))
    assert t1[2][-2]==t1[3][-2]=='negative' and t1[15][-2]=='positive'
    assert t2[2][-5:]==['0~30','30~60','60~90','90~120','>120']
    assert t2[3][-5:]==['0~40','40~50','50~60','60~70','>70']
    assert t2[15][-5:]==['95~100','90~95','80~90','80~70','0~70']
    assert t2[7][-5]=='0~0.8'
    assert not any(str(n) in set(sum(t7,[])) for n in numbers)
    assert t7[3][1]=='X3' and t7[3][2]=='0.1325'
    weight=[D(r[-1]) for r in t1[1:]]
    mu=[r[j:j+6]for j in (0,6)for r in t3[1:]]
    assert [r[0] for r in mu]==['μ'+str(j) for j in range(1,17)]
    mu=[tuple(D(x)for x in r[1:])for r in mu]
    cl=collections.defaultdict(list)
    for i,v in enumerate(mu,1):cl[v].append(i)
    same=[c for c in cl.values()if len(c)>1]
    assert same==[[2,3,15],[7,12]]
    assert sum(weight)==1 and all(sum(r)==1 for r in mu)
    groups=[(0,16),(0,8),(8,12),(12,16)]
    def calc(rows):
        return [list(itertools.accumulate(sum(w*v for w,v in zip(weight[a:b],col))/sum(weight[a:b]) for col in zip(*rows[a:b]))) for a,b in groups]
    c=calc(mu)
    permuted=0
    for pi in itertools.product(*(itertools.permutations(C)for C in same)):
        other=mu.copy()
        for C,p in zip(same,pi):
            for i,j in zip(C,p):other[i-1]=mu[j-1]
        assert other==mu and calc(other)==c
        permuted+=1
    assert permuted==12
    assert t4[-1][0]=='2020' and t5[-3][0]=='2020'
    assert [r[-7] for r in t5[-3:]]==['Pressure','State','Response']
    actual=[t4[-1][-6:-1]]+[r[-6:-1]for r in t5[-3:]]
    assert all(next((i+1 for i,x in enumerate(z) if x>D('0.5')),None)==next((i+1 for i,x in enumerate(v) if D(x)>D('0.5')),None)for z,v in zip(c,actual))
    meta,city=public_data()
    assert cities==list(city)
    obs=[city[k][2008] for k in cities]
    test=[[i+1 for i,x in enumerate(row)if x==n] for row,n in zip(obs,numbers)]
    common=[i+1 for i,items in enumerate(zip(*obs)) if list(items)==numbers]
    assert common==[3] and len(test)==5
    def ends(k,v):
        if k==2:return 'I' if v<30 else 'V' if v>120 else '-'
        if k==3:return 'I' if v<40 else 'V' if v>70 else '-'
        if k==15:return 'I' if v>95 else 'V' if v<70 else '-'
        raise ValueError
    def codes(a,indices):
        return [ends(k,a[j-1])for k,j in zip([2,3,15],indices)]
    book={}
    for y,a in city['Kunming'].items():
        original=codes(a,[2,3,15]);swap=codes(a,[3,2,15])
        book[str(y)]=dict(values=[str(a[j-1])for j in (2,3,15)],correct=original,swap=swap)
    assert book['2008']['correct']==book['2008']['swap']==['V']*3
    assert book['2020']['correct']==book['2020']['swap']==['I']*3
    boundaries=[(y,j,v)for y,q in book.items()for j,v in enumerate(q['values'][:2],2)if D(v)in (30,40,70,120)]
    for y,j,v in boundaries:
        assert (y,j,D(v))==('2013',2,D('70'))
    differing=[y for y,q in book.items()if q['correct']!=q['swap']]
    return dict(source=src,annual=meta,xml_p_zero_based=[paras.index(x) for x in (p0,p1,report)],
        names=[t1[i][-5:]for i in [2,3,15]],repeated_printed=same,pointer_variants=permuted,
        calculated_cumulative=[[str(v) for v in r]for r in c],published=actual,
        local_t7=[t7[0],t7[3]],report_match=quoted[0],names_order=cities,reported=numbers,
        same_number_fields=test,same_vector=common,industrial_2008=[str(x[1])for x in obs],
        years=book,boundaries=[list(z) for z in boundaries],distinguishing_endpoints=differing)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    result=run()
    p=ROOT/'昆明同值来源.json'
    if sys.argv[1]=='--make':
        with p.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=1)
    assert json.loads(p.read_bytes())==result
    for k in ['xml_p_zero_based','repeated_printed','pointer_variants','report_match','same_number_fields','same_vector','distinguishing_endpoints']:
        print(k,result[k])
