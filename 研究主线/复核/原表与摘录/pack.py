"""Prepare identical question strings, independent packets and a private answer key."""
from screen import *
from keylib import key,tasks
import csv,json
P=R/'材料'
M=('full','short')
def select():
    xmlstat=read('结构.json')['stats']
    manual={};machine={};audit={}
    for line in Path('取舍.tsv').read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('#') or not line:continue
        k,yes,r,g,why=line.split('\t')
        assert k not in audit and len(why)>8
        s=xmlstat[k]
        record=audit[k]=dict(include=yes=='1',repeat=r,other=g,note=why,naive=s['rank'] if not s['reason'] else None)
        if s['reason']:
            assert yes=='0'
            continue
        d=article(k)
        prev=set()
        for p,v in d['refs'].items():
            obj={i for i in v if i.startswith('T')}
            if p==r:assert prev&obj
            if p==g:assert obj
            prev|=obj
        assert all(z=='-' or z in d['refs'] for z in [r,g])
        if yes=='1':
            assert not r==g=='-'
            manual[k]=record['rank']=0 if r!='-' and g!='-' else 1 if g!='-' else 2
            machine[k]=s['rank']
    assert set(xmlstat)==set(audit)
    def rotate(scores):
        order={g:sorted([k for k in scores if k[0]==g],key=lambda k:(scores[k],k)) for g in 'abcd'}
        pool=[items[n] for n in range(16) for items in order.values() if len(items)>n]
        return dict(order=order,chosen=pool[:8])
    return {'actual':rotate(manual),'wordlist':rotate(machine),'audit':audit}
def xmlcheck(k,a):
    xml=origin(k)
    tr=et.parse(str(xml),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
    b=tr.find('body')
    objs={}
    for elem in b.iter('fig','table-wrap'):
        obj=elem.get('id')
        literal=words(elem.find('label'))
        number=re.search(r'\d+',literal)[0]
        token=('T' if elem.tag=='table-wrap' else 'F')+str(int(number))
        assert token in a['full'] and a['full'][token].startswith(literal)
        assert str(int(re.search(r'(\d+)$',obj)[1]))==str(int(number)),obj
        assert token not in objs.values() and obj not in objs
        objs[obj]=token
        if token[0]=='T':
            assert a['tables'][token]['id']==obj and a['tables'][token]['grids']==1
            assert len(list(elem.iter('tr')))==len(a['tables'][token]['rows'])>0
    links=[];mismatch=[];other=[]
    for elem in b.iter('xref'):
        if elem.get('ref-type') not in ('table','fig'):continue
        ids=[objs[o] for o in elem.get('rid').split()]
        anchor=words(elem)
        for tag in ids:
            match=tag[1:] in re.findall(r'\d+',anchor)
            if not match:mismatch.append([tag,anchor])
        parents=[x.tag for x in elem.iterancestors()]
        outside=next((name for name in ('supplementary-material','fig','table-wrap','caption','fn','ref-list') if name in parents),None)
        if outside is not None:
            other.append([outside,anchor,ids])
        else:links+=ids
    assert links==[x for items in a['refs'].values() for x in items],(k,links,a['refs'])
    assert list(a['short'])==[z for z in a['full'] if z in a['refs'] or z in objs.values()]
    assert not any(a['short'][i]!=a['full'][i] for i in a['short'])
    return dict(raw_id=objs,targets=len(links),other=other,table_targets=sum(t.startswith('T') for t in links),
                mismatches=mismatch,plaintext={p:t[:90] for p,t in a['short'].items() if a['refs'].get(p)==[]})
def packet(a,m):
    hdr='范围为出版主文章（题名、摘要、正文、图表说明及表体，按 XML 顺序，图像和附录未给）。' if m=='full' else '范围为摘录（正文明确引用图表的段落和图表说明，保留原编号，未给表体、图像、摘要和许多段落）。'
    assert all(not('\t' in txt or '\n' in txt or '\r' in txt)for txt in a[m].values())
    return (hdr+'\n'+''.join(p+'\t'+txt+'\n' for p,txt in a[m].items())).encode('utf8')
def install(p,content,make):
    if make:
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as f:f.write(content)
    assert p.read_bytes()==content,str(p)
def jput(p,obj,make):
    install(p,(json.dumps(obj,ensure_ascii=False,indent=1)+'\n').encode('utf-8'),make)
def generate(make):
    for x in ['取件前','题录前','原件前','原件后']:verify(x+'.json')
    roster=select()
    chosen=roster['actual']['chosen']
    assert chosen==['a13','b02','c03','d00','b03','c06','d05','b05'],chosen
    print('selection',chosen,roster['wordlist']['chosen'])
    cards={};info={}
    for k in chosen:
        a=article(k)
        info[k]=dict(doi=a['doi'],**xmlcheck(k,a))
        cards[k]=key(k)
        for m in M:
            data=packet(a,m)
            install(P/k/(m+'.txt'),data,make)
            info[k][m]=dict(blocks=len(a[m]),bytes=len(data),characters=sum(map(len,a[m].values())))
        jput(P/k/'tasks.json',tasks(cards[k]),make)
        print(k,info[k]['targets'],info[k]['table_targets'],info[k]['mismatches'],info[k]['plaintext'])
    jput(R/'名单.json',roster,make)
    jput(R/'输入核对.json',info,make)
    jput(R/'核验键.json',cards,make)
    print('n',sum(map(len,cards.values())),Counter(row['kind'] for items in cards.values() for row in items),free())
    return cards
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    generate(sys.argv[1]=='--make')
