"""The published paper, two letters and three supplementary tables. Text and coordinates only."""
from collect import HERE, F, SRC, DOI, digest, load, ET, zipfile, re
from struct import unpack_from
from decimal import Decimal as D
def verify_sources():
    logs=load(HERE/'回执.json');letters=load(HERE/'修订回执.json')
    assert digest(SRC.read_bytes())==logs['sha']==load(SRC.with_suffix('.json'))['sha256']
    assert digest((HERE/'回看修订前.md').read_bytes())==letters['record']
    assert [v['number']for v in logs['files']]==[8,6,7,12,13]
    for x in logs['files']:assert x['ok']and x['sha256']==digest((HERE/x['name']).read_bytes())
    for n in (16,17):
        assert digest((HERE/f's0{n}.docx').read_bytes())==letters['result']['pone.0278188.s0'+str(n)]['sha256']
    for pack in ['full','short']:
        assert digest((F/'材料/c03'/(pack+'.txt')).read_bytes())==load(F/'阅读前.json')['files']['材料/c03/'+pack+'.txt']
def docx(n):
    with zipfile.ZipFile(HERE/('s%03d.docx'%n))as z:
        t=ET.fromstring(z.read('word/document.xml'))
    tag='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    def val(c):return ' '.join(''.join(x.text or '' for x in c.iter(tag+'t')).split())
    return [val(p)for p in t.find(tag+'body').findall(tag+'p')if val(p)],[[val(c)for c in r.findall(tag+'tc')]for r in t.iter(tag+'tr')]
def emf(n):
    # Read only EMR_EXTTEXTOUTW records. Check country, group and basic population totals independently.
    with zipfile.ZipFile(HERE/('s%03d.docx'%n))as z:
        b=z.read('word/media/image1.emf')
    i=0;pieces={}
    while i<len(b):
        typ,size=unpack_from('<II',b,i)
        assert size>=8 and i+size<=len(b)
        if typ==84:
            x,y,length,offset=unpack_from('<iiII',b,i+36)
            assert 0<length and 0<offset and offset+length*2<=size
            t=b[i+offset:i+offset+length*2].decode('utf-16-le').strip()
            pieces.setdefault(y,[]).append((x,t))
        i+=size
    assert i==len(b)
    row=lambda y:[s for _,s in sorted(pieces[y])]
    assert row(4)==['Malawi','Tanzania','Nigeria']
    assert row(33)==['Pooled','Women','Men']*3
    assert row(1419)[0]=='Observations'and row(1448)[0]=='Rho'
    numbers=[int(s.replace(',','')) for s in row(1419)[1:]]
    assert len(numbers)==len(row(1448))-1==9
    assert all(numbers[j]==numbers[j+1]+numbers[j+2] for j in (0,3,6))
    return {str(y):[list(w)for w in sorted(pieces[y])]for y in (4,33,1419,1448,1475)}
def text():
    return dict(row.split('\t',1)for row in (F/'材料/c03/full.txt').read_text(encoding='utf8').splitlines()[1:])
def manuscript():
    d=text()
    title=d['TITLE']
    assert 'natural logarithm of hourly pay' in d['P16']
    assert 'D=E[Y_(M)]−E[Y_(F)]' in d['P21'] and 'exponentiated' in d['P21']
    assert 'women earn 40 to 46 percent less than men' in d['A1']
    for substring in ['40 percent in Nigeria to 46 percent in Malawi and Tanzania','12 percent in Tanzania over 44 percent in Malawi to 77 percent in Nigeria']:
        assert substring in d['P27']
    for substring in ['moves in the same direction for both men and women in rural Nigeria','negative selection bias for rural men in Nigeria','43 percent compared to 77 percent']:
        assert substring in d['P31']
    assert '43 percent' in d['P37']and 'nearly twice' in d['P37']
    assert '25 percent in Malawi' in d['P39']and '35 percent in North Nigeria' in d['P39']and '29 percent in Tanzania' in d['P39']
    assert not re.search(r'\b(?:77|43)\b',d['P39'])
    assert not any(x in d['P39'] for x in ('adjusted','Heckman','unadjusted','selection'))
    first,_=docx(16);second,_=docx(17)
    assert len(first)==81 and len(second)==24
    assert 'exp(0,528)' in first[24]and '70% less' in first[24]
    assert 'moved tables S6, S7 and S10' in first[26]
    assert all('in rural Nigeria' in first[t]and '43 percent compared to 77 percent' in first[t]for t in (41,79))
    assert 'compare our non-farm gender pay gap estimates' in first[44] and d['P39']in first[45]
    assert 'relevance' in second[15]and 'exogeneity'in second[15]
    assert 'overlapping support' in second[18] and 'five groups' in second[18]
    s2=(HERE/'s012.txt').read_text(encoding='latin1').splitlines()
    s3=(HERE/'s013.txt').read_text(encoding='latin1').splitlines()
    assert 'oaxaca9' in s2[194] and 'rural==1' in s2[195]
    assert 'oaxaca' in s3[304]and 'rural==1'in s3[305] and 'pooled'in s3[305]
    assert 'model1(heckman' in s3[308] and 'model2(heckman' in s3[309]
    assert 'rural==0' in s3[315]
    # Table 4 independently via the publisher XML. No rendered table cell labels required.
    label=lambda n:' '.join(''.join(n.itertext()).split())
    tab,=[t for t in ET.parse(SRC).find('body').iter('table-wrap')if t.get('id')=='pone.0278188.t004']
    t4=[[label(c)for c in row if c.tag in ('td','th')] for row in tab.find('.//table').iter('tr')]
    h,s8=docx(8)
    assert 'Heckman' in h[0]
    assert len(t4)==37 and len(s8)==38
    assert t4[0]==s8[0]==['','Malawi','Tanzania','Nigeria']
    assert t4[1]==s8[1]==['']+['Rural','Urban']*3
    for i in (2,5,7,8,10,36):
        assert len(t4[i])==len(s8[i])==7
        if i==2:assert t4[i][0]=='Mean gender pay gap' and s8[i][0]=='Adjusted gender pay gap'
        else:assert t4[i][0]==s8[i][0]
    assert t4[5]==s8[5]and t4[36]==s8[36]
    coords={}
    for j,n in enumerate((6,7)):
        caption,_=docx(n)
        assert ['rural','urban'][j]in caption[0]
        a=emf(n)
        assert [t[1] for t in a['1419'][1::3]]==s8[36][j+1::2]
        assert [t[1] for t in a['1448'][-2:]]==[['0.087','-0.880***'],['-0.870***','-0.865***']][j]
        coords['S'+str(n)]=a
    return dict(doi=DOI,title=title,headers=coords,table4={str(j):t4[j-1]for j in (1,2,3,6,8,9,11,37)},
            s8={str(j):s8[j-1]for j in (1,2,3,6,8,9,11,37,38)})
if __name__=='__main__':
    verify_sources()
    v=manuscript()
    print(v['title'],v['table4']['3'],v['s8']['3'])
