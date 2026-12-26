"""Limited controlled pairs: keep an identical excerpt and number of printed 3.58s."""
from pack import R,article,read,verify,origin,document,packet,et
from dispatch import sha,write
from pathlib import Path
import tempfile,sys,hashlib,re
from collections import Counter
def dig(x):return hashlib.sha256(x).hexdigest()
def make():
    verify(R/'阅读前.json')
    verify(R/'原件后.json')
    k='d05'
    data=article(k);xml=origin(k)
    abstract=read(R/'同摘录构造.json')
    assert sha(xml)==abstract['original_sha']
    # Coordinates within XML rows before materializing row-spans; both are physical column 4.
    points=[('T9R8',9,8,4,'I'),('T9R10',9,10,4,'T'),('T11R9',11,9,3,'I'),('T11R11',11,11,3,'T')]
    for label,n,r,c,which in points:
        t=data['full'][label]
        assert '4=3.58' in t and ('5=0.94' if which=='I' else '5=0.69') in t
        parent=t if n==9 else data['full']['T11R'+str(r-1)]
        assert ('Intrinsic' if which=='I' else 'Total') in parent
    assert 'experimental class' in data['full']['T11'] and 'post-test' in data['full']['T9']
    assert 'experimental class surged from 2.77 to 3.58' in data['full']['P81']
    examples=[]
    with tempfile.TemporaryDirectory(prefix='print_grid_') as root:
        for variant in abstract['edited']:
            for keep in ('T','I'):
                tr=et.parse(str(xml),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
                a=tr.find('front/article-meta/abstract/p')
                for child in list(a):a.remove(child)
                a.text=data['full']['A1'].replace(abstract['removed'],variant['insert'])
                tables={int(''.join(t.find('label').itertext()).split()[-1].strip('.')):t for t in tr.find('body').iter('table-wrap')}
                for label,n,r,c,which in points:
                    target=list(tables[n].iter('tr'))[r-1][c-1]
                    assert target.text=='3.58' and len(target)==0
                    if which!=keep:target.text='[NR]'
                p=Path(root)/'temp.xml';tr.write(str(p),encoding='utf-8')
                x=document(p,main=True)
                diff={name for name,value in x['full'].items() if data['full'][name]!=value}
                assert diff=={'A1'}|{lab for lab,n,r,c,wh in points if wh!=keep}
                printed=[name for name,t in x['full'].items() if '3.58' in t]
                assert printed==['A1','P81']+[lab for lab,n,r,c,wh in points if wh==keep]
                assert packet(x,'short')==packet(data,'short')
                assert sum(t.count('3.58') for t in x['full'].values())==4
                referent='T' if variant['points_to']=='total motivation' else 'I'
                assigned=[referent,'T',keep,keep]
                examples.append(dict(order=variant['order'],pointer=variant['pointer'],retained=keep,
                    prior=variant['prior'],n=len(set(assigned)),printed=printed,
                    credit=[int(v not in assigned[:i]) for i,v in enumerate(assigned)],
                    excerpt=dig(packet(x,'short')),full=dig(packet(x,'full')),length=len(packet(x,'full')),
                    surfaces=sorted(y for t in x['full'].values() for y in re.findall(r'(?<!\w)(?:3\.58|\[NR\])',t))))
    assert len({z['excerpt']for z in examples})==1
    assert len({z['length']for z in examples})==1
    assert len({z['full']for z in examples})==8
    assert len({tuple(z['surfaces']) for z in examples})==1
    assert all(z['n']==sum(z['credit']) for z in examples)
    assert Counter((z['prior'],z['n'])for z in examples)==Counter({('N',2):4,('Y',1):2,('Y',2):2})
    # Optimal fixed subset vs optimal adaptive direct-field inspection.
    answers={'prior':lambda z:z['prior'],'n':lambda z:z['n'],'both':lambda z:(z['prior'],z['n'])}
    # a reads the whole abstract relation. b reads the row identity retaining 3.58 in either table.
    def qval(x,q):return x['prior'] if q=='a' else x['retained']
    opts={}
    for task,goal in answers.items():
        def inspect(xs,allowed):
            if len({goal(x) for x in xs})==1:return (0,0,'done')
            if not allowed:return (99,99,'unknown')
            costs=[]
            for q in sorted(allowed):
                groups=[[x for x in xs if qval(x,q)==v]for v in sorted({qval(x,q)for x in xs})]
                if len(groups)==1:continue
                sub=[inspect(g,allowed-{q})for g in groups]
                costs.append((1+max(s[0]for s in sub),1+sum(len(g)*s[1] for g,s in zip(groups,sub))/len(xs),q))
            return min(costs,default=(99,99,'unknown'))
        opts[task]=list(inspect(examples,{'a','b'}))
    assert opts['prior'][:2]==[1,1.0] and opts['both']==[2,1.5,'a'] and opts['n'][:2]==[2,1.5]
    assert sha(xml)==abstract['original_sha']
    return dict(meaning='Constructed direct printed means only. I=intrinsic, T=total. [NR] means not reported in that cell.',versions=examples,
                optimum_worst_average_first=opts)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    output=make()
    if sys.argv[1]=='--make':write(R/'同数异项.json',output)
    assert output==read(R/'同数异项.json')
    print(Counter((x['prior'],x['n']) for x in output['versions']), output['optimum_worst_average_first'])
