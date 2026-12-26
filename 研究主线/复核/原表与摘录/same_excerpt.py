"""Four constructed abstract variants, plus two layout variants. Never change the frozen inputs."""
from pack import R,verify,read,origin,article,document,packet,et
from dispatch import sha,write
import re,hashlib,tempfile,sys
from collections import Counter
from pathlib import Path
def digest(data):return hashlib.sha256(data).hexdigest()
def check():
    verify(R/'阅读前.json')
    verify(R/'原件后.json')
    k='d05'
    data=article(k)
    xml=origin(k)
    original=sha(xml)
    short=packet(data,'short')
    assert short==(R/'材料/d05/short.txt').read_bytes()
    src=data['full']['A1']
    frag=re.search(r'; in terms of intrinsic motivation, the mean value of the post-test was 3\.58,.*?of 1\.070\.',src)[0]
    assert frag.count('3.58')==2 and '0.94' in frag and '0.69,' in frag and 'total motivation' in frag
    assert 'overall motivation, the mean of the experimental class surged from 2.77 to 3.58' in data['full']['P81']
    assert '1x2=Intrinsic' in data['full']['T9R8'] and '4=3.58 | 5=0.94' in data['full']['T9R8']
    assert '1x2=Total' in data['full']['T9R10'] and '4=3.58 | 5=0.69' in data['full']['T9R10']
    assert [p for p,t in data['full'].items() if '3.58' in t]==['A1','P81','T9R8','T9R10','T11R9','T11R11']
    changed=[];layouts=[]
    with tempfile.TemporaryDirectory(prefix='paired_text_') as root:
        for order in [0,1]:
            for pointer in [0,1]:
                tr=et.parse(str(xml),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
                a=tr.find('front/article-meta/abstract/p')
                # All four variants flatten inline italics within this abstract only.
                for child in list(a):a.remove(child)
                names=['intrinsic motivation','total motivation'][::(-1 if order else 1)]
                middle='. Consider '+names[0]+' and '+names[1]+'. For the '+['former','latter'][pointer]+', the experimental class had a post-test mean of 3.58.'
                a.text=src.replace(frag,middle)
                p=Path(root)/f's{order}{pointer}.xml'
                tr.write(str(p),encoding='utf-8')
                model=document(p,main=True)
                assert list(model['full'])==list(data['full'])
                assert all(v==data['full'][n] for n,v in model['full'].items() if n!='A1')
                assert model['full']['A1']==a.text and a.text.count('3.58')==1
                assert packet(model,'short')==short
                antecedent=re.search(r'Consider (.*?) and (.*?)\. For the (former|latter),',a.text)
                name=antecedent[1 if antecedent[3]=='former' else 2]
                assert (name=='total motivation')==(order!=pointer)
                seq=[('A1',name),('P81','total motivation'),('T9R8','intrinsic motivation'),('T9R10','total motivation'),('T11R9','intrinsic motivation'),('T11R11','total motivation')]
                assert 'Intrinsic' in data['full']['T11R8'] and 'Total' in data['full']['T11R10']
                used=set();credit={}
                for n,e in seq:
                    credit[n]=int(e not in used)
                    used.add(e)
                assert len(used)==sum(credit.values())==2
                assert credit['P81']+credit['T9R8']==1
                assert credit['P81']==int(order==pointer)
                changed.append(dict(order=order,pointer=pointer,insert=middle,points_to=name,
                       size=len(a.text),prior='Y' if not credit['P81'] else 'N',
                       first=credit,content_count=len(used),full_digest=digest(packet(model,'full')),
                       short_digest=digest(packet(model,'short'))))
        # A separate layout test. Table 12 can move after its earlier explicit mention.
        for move in (False,True):
            tr=et.parse(str(xml),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
            body=tr.find('body')
            slot=next(z for z in body.iter('p') if ''.join(z.itertext()).startswith('This study performed an independent sample t-test on English proficiency scores'))
            table=next(t for t in body.iter('table-wrap') if ''.join(t.find('label').itertext()).strip(' .')=='Table 12')
            if move:slot.addnext(table)
            path=Path(root)/f'l{int(move)}.xml'
            tr.write(str(path),encoding='utf-8')
            model=document(path,main=True)
            assert model['full']==data['full'] and model['short']==data['short']
            seq=[z for z,t in model['full'].items() if '61.20' in t]
            assert seq==(['T12R2','P84','T15R2'] if move else ['P84','T12R2','T15R2']),seq
            layouts.append(dict(moved=move,report_order=seq,first_at_P84=seq[0]=='P84',
                             full_digest=digest(packet(model,'full')),short_digest=digest(packet(model,'short'))))
    assert original==sha(xml) and len({r['short_digest'] for r in changed})==1 and len({r['full_digest'] for r in changed})==4
    assert len({r['size']for r in changed})==1
    assert len({r['short_digest']for r in layouts})==2
    assert len({(r['order'],r['pointer'],r['prior'])for r in changed})==4
    for attr in ['order','pointer','short_digest']:
        assert all(Counter(z['prior'] for z in changed if z[attr]==val)['Y']*2==sum(z[attr]==val for z in changed) for val in {x[attr] for x in changed})
    return dict(doi=data['doi'],original_sha=original,removed=frag,edited=changed,layout=layouts)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    result=check()
    if sys.argv[1]=='--make':write(R/'同摘录构造.json',result)
    assert read(R/'同摘录构造.json')==result
    print('same short version',len(result['edited']),[x['prior']for x in result['edited']])
    print('different layout', [x['report_order']for x in result['layout']])
