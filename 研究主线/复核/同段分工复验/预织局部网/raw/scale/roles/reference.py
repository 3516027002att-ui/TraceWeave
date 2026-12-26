"""Keep author report, model-implied algebra, and independent checks as separate layers."""
from pathlib import Path
import sys
D0=Path(__file__).resolve().parent
sys.path.insert(0,str(D0.parent))
from corrected import *
from decimal import Decimal as Dec
A=D0
def val(v):return Dec(v.replace('−','-'))
def events(s,d):
    return {k:dict(span=[i,i+len(w)],value=w)for k,(i,w)in d.items()if s[i:i+len(w)]==w}
def four(k,s,b,rows):
    pos,values,names,p,future=(([256,302,352,583,755,802,849,902],['0.653','0.246','0.205','0.050'],['staff training','job satisfaction','university productivity'],34,38)if k=='o28'else ([256,336,399,493,709,771,838,1013],['−0.134','0.119','−0.546','−0.065'],['flexible work arrangements','job satisfaction','job stress'],52,57))
    y=2 if k=='o28'else 1
    assert [q[y]for q in rows[1:]]==values
    p0,p1=['p','t']if k=='o28'else ['t','p']
    Z=events(s,{tag+'/'+name:(x,w)for tag,xx in [(p0,pos[:4]),(p1,pos[4:])]for name,x,w in zip('dabm',xx,values)})
    assert len(Z)==8
    d,a,bb,m=map(val,values)
    assert (a*bb).quantize(Dec('.001'))==m
    ps=[text(u)for u in b.iter('p')]
    assert ps[p]in s
    names_map='ST JS UPR'.split()if k=='o28'else ['Flexible work arrangements','Job satisfaction','Job stress']
    links=[(0,2),(0,1),(1,2),(0,1,2)]
    cleanup=lambda z:re.sub(r'\s+','',z.lower())
    assert [cleanup('->'.join(names_map[i]for i in r))for r in links]==[cleanup(r[y-1])for r in rows[1:]]
    probes={p1+'/'+name:[p0+'/'+name]for name in 'dabm'}
    probes[p0+'/m']=[p0+'/a',p0+'/b']
    return dict(variables=names,printed=Z,paths=dict(zip('dabm',[list(x)for x in links])),table=rows,report=[p,ps[p]],later=[future,ps[future]],
        test=probes,derived_only=dict(product=str(a*bb),printed=str(m),exchanges=[dict(first=str(x),second=str(z),
              product_ok=x*z==a*bb,signs_ok=x*a>0 and z*bb>0,labels_ok=x==a and z==bb) for x,z in ((a,bb),(bb,a))]))
def central(s,body,t9,t10):
    Z=events(s,{'p/c':(942,'0.986'),'p/a':(1152,'0.6'),'p/b':(1241,'0.775'),'p/third':(1403,'0.352'),'p/m':(1559,'0.465'),'p/d':(1574,'0.352'),'p/r':(1689,'0.47'),'t/a':(2595,'0.6'),'t/c':(2603,'0.986'),'t/b':(2612,'0.775'),'t/d':(2734,'0.352'),'boot/c':(4496,'1.822'),'boot/d':(4559,'1.488'),'boot/m':(4624,'0.334')})
    assert len(Z)==14
    V={k:val(x['value'])for k,x in Z.items()}
    assert [t9[15][j]for j in (2,4,5)]==['0.6***','0.986***','0.775***']
    assert t9[16][-1]=='(b)' and t9[19][-1]=='0.352***(c’)'
    assert t9[15][0].startswith('SC(')and t9[19][0].startswith('TSE(')
    pars=list(body.iter('p'))
    assert 'standardized regression coefficients' in text(pars[72])and 'mediating effect' in text(pars[73])
    assert [val(z[1])for z in t10[3:]]==[V['boot/'+k]for k in 'cdm']
    assert all(val(z[4])>0 and val(z[6])>0 for z in t10[3:])
    assert V['boot/c']==V['boot/d']+V['boot/m']
    a,c=V['p/a'],V['p/c']
    analyses={}
    for name,index in [('literal',['p/b','p/d']),('row',['p/d','p/b'])]:
        b,d=[V[k]for k in index];ab=a*b
        # Conservative nearest-last-place rounding uncertainty: a has just one decimal.
        al,ah=a-Dec('.05'),a+Dec('.05');epsilon=Dec('.0005')
        lo=(d-epsilon)+al*(b-epsilon)-(c+epsilon)
        hi=(d+epsilon)+ah*(b+epsilon)-(c-epsilon)
        analyses[name]=dict(paths=['p/a',*index],ab=str(ab),share=str(ab/c),sum=str(d+ab),gap=str(d+ab-c),
            rounded_gap=[str(lo),str(hi)],sum_possible=lo<=0<=hi,report_ok=ab==V['p/m']and(ab/c).quantize(Dec('.01'))==V['p/r'],
            sign_ok=ab*d>0)
    assert not analyses['literal']['sum_possible']and analyses['literal']['report_ok']
    assert analyses['row']['sum_possible']and not analyses['row']['report_ok']
    return dict(variables=['school climate','teacher self-efficacy','teacher job satisfaction'],printed=Z,table=t9,boot=t10,analysis=analyses,
        boot_share=str(V['boot/m']/V['boot/c']),test={'p/m':['p/a','p/b'],'p/d':['p/third'],'p/r':['p/m','p/c'],'t/a':['p/a'],'t/b':['p/b'],'t/c':['p/c'],'t/d':['p/d']},
        alternative_recompute={'p/m':['p/a','p/third']})
def build_graph(write):
    tk=tokenizers()
    out={};texts={}
    for k in ('o04','o28','o40'):
        q=read(U/'researcher.json')[k];src=D/q['path'];assert sha(src)==q['source']
        body=ET.parse(src).getroot().find('body');full,_,_,_=parse(src)
        def table(j):
            t=body.find('.//table-wrap[@id="'+q['doi'].split('journal.')[1]+'.t%03d'%j+'"]')
            return [[text(x).strip()for x in r]for r in t.iter('tr')]
        if k=='o40':
            start=full.index('The causal steps approach')
            end=full.index('This study first analyzed',start);s=full[start:end];graph=central(s,body,table(9),table(10))
        else:
            start,end=q['selection']['bounds'];s=full[start:end];graph=four(k,s,body,table(5))
            assert sha_text(s)==q['selection']['hash']
        h=sha_text(s);lens={m:len(t.encode(s,add_special_tokens=False).ids)for m,t in tk.items()}
        assert max(lens.values())<=2048
        out[k]=dict(doi=q['doi'],source=q['source'],bounds=[start,end],tokens=lens,hash=h,graph=graph)
        if k=='o40':texts[h]=s
    if write:
        put(A/'reference.json',out);(A/'text').mkdir()
        for h,x in texts.items():
            with (A/'text'/(h+'.txt')).open('xb')as w:w.write(x.encode())
    assert read(A/'reference.json')==out and all(sha(A/'text'/(h+'.txt'))==h for h in texts)
    index=dict(plan=sha(A/'design.md'),code=sha(Path(__file__)),graph=sha(A/'reference.json'),order=sorted(texts),new=sha(U/'inventory.json'),parent=sha(B/'corrected.py'))
    if write:put(A/'inventory.json',index)
    assert read(A/'inventory.json')==index
    print(index['graph'],out['o40']['graph']['analysis'])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    build_graph(sys.argv[1]=='write')
