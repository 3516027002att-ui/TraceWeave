"""Small executable witnesses from original XML. Research-side checks, no model training or factual adjudication."""
from corpus import *
from decimal import Decimal as V
from itertools import product,permutations
from collections import Counter
def rows(b,n):
    w,=[t for t in b.iter('table-wrap')if t.get('id','').endswith('.t%03d'%n)]
    return [[text(v).strip()for v in row]for row in w.iter('tr')]
def number(x):
    return V(re.match(r'[+−-]?(?:\d*\.)?\d+',x)[0].replace('−','-'))
def init(name):
    if name[:1].isnumeric():q=read(B/'researcher.json')[name]
    elif name=='c30':q=read(B/'decisions/dev/private.json')['test_c30']
    else:
        q,=[v for k,v in read(B/'long/dev/private.json').items()if k.split('_')[0]==name]
    f=D/q['path'];assert sha(f)==q['source']
    b=ET.parse(f).getroot().find('body');ps=[text(t)for t in b.iter('p')]
    return b,ps,dict(doi=q['doi'],xml=q['source'],path=q['path'])
def address(ps,i,words):
    p=ps[i];a=p.index(words)
    return [i,a,a+len(words),words]
def ranges():
    b,ps,d=init('0-b13')
    for n,v in [(3,0),(4,1)]:
        t=rows(b,n);p=n+35
        assert t[0][7:9]==['Raw-consist','PRI-consist']
        claim=list(map(V,re.findall(r'\d+\.\d+',ps[p])))
        assert len(claim)==4
        data=[[number(row[i])for i in (8,7)]for row in t[1:]]
        ok=[];witness=[]
        for j in range(2):
            lo,hi=claim[2*j:2*j+2]
            f=[i+1 for i,x in enumerate(data)if lo<=x[j]<=hi]
            ok.append(f);witness+=[[i+1 for i,x in enumerate(data)if x[j]==a]for a in [lo,hi]]
        common=sorted(set.intersection(*map(set,ok)))
        possible=all(set(q)&set(common)for q in witness)
        assert all(witness)and possible==bool(v)
        if n==3:
            assert len(data)==10 and witness[2]==[10]and data[9]==[V('.030'),V('.752')]
            assert 10 not in common
        # Exact count by inclusion-exclusion. Every selected subset must hit all four endpoint witness sets.
        def count(pool,need):
            return sum((-1)**sum(bits)*2**len(set(pool)-set().union(*(set(a)for a,j in zip(need,bits)if j)))for bits in product((0,1),repeat=len(need)))
        joint=count(common,witness)
        separate=[count(ok[i],witness[2*i:2*i+2])for i in range(2)]
        assert all(separate)and bool(joint)==possible
        if n==3:
            exact=0
            for mask in product((0,1),repeat=len(data)):
                group=[u for u,k in zip(data,mask)if k]
                exact+=int(bool(group)and [f(u[z]for u in group)for z in [0,1]for f in [min,max]]==claim)
            assert exact==joint
        d[str(n)]=dict(p=p,endpoints=claim,witness=witness,common=common,independent_choices=separate,common_choices=joint,all_rows=[f(u[j]for u in data)for j in [0,1] for f in [min,max]])
    return d
def order():
    b,ps,d=init('3-t03');t=rows(b,5)
    assert t[0][1]=='Whole day'and t[-1][0]=='R2'
    col=[number(row[1])for row in t[1:-1]]
    seq=[number(x)for x in re.findall(r'-?\d+\.\d+',ps[69])]
    assert len(seq)==len(col)==13 and sorted(seq)==sorted(col)
    neg=[x for x in seq if x<0]
    assert neg==sorted(neg,key=abs,reverse=True)and neg!=sorted(neg,reverse=True)
    assert 'largest negative impact'in ps[69]
    return dict(d,table=5,p=69,negative=neg,positions=[col.index(x)+1 for x in neg],largest_later=address(ps,69,'The road growth coefficient has the largest negative impact'))
def triangle():
    b,ps,d=init('1-d05');t=rows(b,6)
    assert len(t)==5
    out={};slots=[]
    for j in range(1,len(t)):
        links=[(abs(number(t[max(i,j)][min(i,j)])),[max(i,j),min(i,j)])for i in range(1,len(t))if j!=i]
        u,k=max(links)
        assert number(t[j][j])>u
        slots.extend([number(t[j][j]),u])
        out[t[j][0]]=dict(location=k,top=u,diag=number(t[j][j]))
    got=[V(v)for v in re.findall(r'0\.\d+',ps[56])]
    assert got[:len(slots)]==slots
    assert [v['location']for v in out.values()].count([3,2])==2
    return dict(d,table=6,p=56,claims=out)
def decomposition():
    b,ps,d=init('p27');t=rows(b,6)
    assert t[10][0]=='H5'and t[10][-1]=='Supported'and 'H5 was supported'in ps[62]
    assert 'DC mediates'in ps[32] and 'a3b3'in t[10][1] and 'a3b3'in ps[62]
    textval=number(re.search(r'β = ([-0-9.]+)',ps[62])[1]);tableval=number(t[10][2])
    assert textval==-tableval==V('-.185')
    total=number(t[2][2]);direct=number(t[4][2]);indirect=number(t[6][1]);ratio=number(t[10][4])
    assert all(str(x)in ps[65] for x in (total,direct,indirect))and str(ratio)+'%'in ps[66]
    assert total==indirect+direct
    others=sum(number(t[j][2])for j in (8,9,12,13,14,16))
    edges={}
    for name,v in [('prose',textval),('table',tableval)]:
        value=others+v
        pct=v/total*100
        edges[name]=dict(H5=v,meanings=['support','single_mediator_DC'],sum=value,printed_total=total,share=pct,
            sum_matches=abs(value-indirect)<=V('.004'),share_matches=abs(pct-ratio)<V('.5'))
    assert not any(edges['prose'][k]for k in ['sum_matches','share_matches'])
    assert all(edges['table'][k]for k in ['sum_matches','share_matches'])
    assert '0.082'in ps[64]and t[16][0]=='H6' and 'a1d21d32b3'in ps[64]
    return dict(d,table=6,H5_effect=[10,2],others=others,indirect=indirect,total=total,ratio=ratio,branches=edges,spans=[address(ps,62,'-0.185'),address(ps,64,'0.082'),address(ps,65,'0.568'),address(ps,66,'35%')])
def mechanisms():
    b,ps,d=init('o64')
    t=rows(b,6);t7=rows(b,7)
    spans=[address(ps,11,'Job demands'),address(ps,11,'job burnout'),address(ps,12,'Job resources'),address(ps,12,'job engagement')]
    r=ps[33];a=r.index('77.480%');x=r.index('H2a');z=r.index('37.679%');y=r.index('H2b')
    assert a<x<z<y
    for j,h in [(1,'77.480%'),(5,'37.679%')]:assert t[j][-1]==h
    assert 'job engagement'in t[1][0].lower()and 'job burnout'in t[5][0].lower()
    assert 'job resources'in r[a:x]and 'job engagement'in r[a:x]
    assert 'job demands'in r[z:y]and 'job burnout'in r[z:y]
    assert 'H3a and H3b are supported'in ps[37] and 'H3a is not supported in the time demand dimension'in ps[37]
    assert 'H3b was not supported on the dimension of relational resources'in ps[37]
    calc=[]
    for j in (3,6,9,12,15):
        assert 'low-high'in t7[j][0]
        lo=number(t7[j-2][-4]);hi=number(t7[j-1][-4]);gap=number(t7[j][1])
        x1,x2=[number(z)for z in t7[j][-2:]]
        calc.append(dict(row=j,from_low=lo-hi,from_high=hi-lo,printed=gap,low_possible=abs(lo-hi-gap)<=V('.0015'),high_possible=abs(hi-lo-gap)<=V('.0015'),excludes_zero=x1*x2>0))
    assert [c['excludes_zero']for c in calc]==[False,True,True,False,True]
    assert not any(c['low_possible']for c in calc)and [c['row']for c in calc if not c['high_possible']]==[9]
    return dict(d,definitions=spans,reported=[['2a',1],['2b',5]],aligned_by_path=[['2b',1],['2a',5]],limited_to=[[3,'3a','time',False],[6,'3a','life',True],[9,'3b','organizational',True],[12,'3b','relational',False],[15,'3b','humanistic',True]],reported_p=33,scope_p=37,table7=calc)
def repeated():
    b,ps,d=init('l23')
    t5,t6=rows(b,5),rows(b,6)
    aligned=[]
    for i in range(3):
        a=ps[20+i].split(' (see')[0];b0=ps[43+2*i].rstrip('.')
        assert a.replace('predict higher levels of student engagement','predicts higher levels of student engagement')==b0.replace('predict higher levels of student engagement','predicts higher levels of student engagement')
        aligned.append([20+i,43+2*i,44+2*i])
    cues=[address(ps,44,'The evidence partially supports this hypothesis.'),
          address(ps,46,'The results fully support this hypothesis.'),
          address(ps,48,'This hypothesis is also partially supported.')]
    table5={r[0]:(V(r[1]),V(r[-1]))for r in t5[1:]}
    mediators={}
    for r in t6[1:]:
        _,m,_=r[0].split(' -> ')
        a,pa=table5['SS -> '+m];b1,pb=table5[m+' -> SE']
        value,p=V(r[1]),V(r[-1])
        assert abs(a*b1-value)<V('.0015')
        assert str(value)in ps[48]
        mediators[m]=dict(first=[a,pa],second=[b1,pb],product=a*b1,indirect=[value,p],test=p<V('.05'))
    assert not mediators['STP']['test']and sum(x['test']for x in mediators.values())==2
    assert 'Table 4'in ps[48]and rows(b,4)[0][1]=='Q²predict'
    return dict(d,source_restatement_judgment=aligned,cues=cues,mediators=mediators,printed_reference=4,numerical_rows=[5,6])
def other():
    out={}
    for k in ['o22','o38','o41','c30']:
        b,ps,d=init(k);out[k]=d
        if k=='o22':
            d['claim']=[(i,p)for i,p in enumerate(ps)if p.startswith(('H4a:','H4b:'))]
            assert len(d['claim'])==2
            d['report']=address(ps,43,'supports hypothesis H4b and rejects H4a')
        if k=='o38':
            d['definition']=address(ps,8,'Workplace bullying has negative impact on workplace bullying')
            d['outcome']=address(ps,39,'negative and significant effect on performance')
            d['row']=rows(b,9)[1]
            assert 'EP'in d['row'][0]and 'H1'in ps[39]
        if k=='o41':
            d['scope']=[address(ps,16,'Within the four analysed sub-groups'),address(ps,108,'For young NEETs'),address(ps,108,'validates research hypothesis H3'),address(ps,108,'but only for this group')]
            d['indicator']=rows(b,3)[19]
            assert 'Barriers to becoming an entrepreneur'in d['indicator'][0]
        if k=='c30':
            t=rows(b,6)
            r=ps[48]
            positive,negative=r.split('On the other hand,')
            assert 'which support the hypothesis'in positive and 'do not support the hypothesis'in negative
            x=re.findall(r'\bH\d+',positive);y=re.findall(r'\bH\d+',negative)
            pro={a:1 for a in x}|{a:-1 for a in y}
            raw={v[0]:v[-1] for v in t[1:]}
            assert len(t)==13 and set(raw)=={'H'+str(i)for i in range(1,13)}
            assert {h for h,v in raw.items()if v=='Not accepted'}=={'H3','H7'}
            tab={h:{'Accepted':1,'Not accepted':-1,'Not Accepted':-1}[v]for h,v in raw.items()}
            assert len(x)+len(y)==len(pro)
            assert len(pro)==len(tab)==12 and set(pro)==set(tab) and Counter(pro.values())==Counter(tab.values())
            assert {a for a in pro if pro[a]!=tab[a]}=={'H2','H5'}
            d.update(p=48,table=6,prose=pro,tab=tab,printed=raw,swapped=['H2','H5'])
    return out
def run(write):
    out=other()
    out.update({'p27':decomposition(),'o64':mechanisms(),'l23':repeated(),'0-b13':ranges(),'3-t03':order(),'1-d05':triangle()})
    data=json.loads(json.dumps(dict(source=sha(Path(__file__)),cases=out),default=str))
    p=B/'witnesses.json'
    if write:put(p,data)
    assert read(p)==data
    print(sha(p),len(out),[out['0-b13'][str(t)]['common_choices']for t in (3,4)],out['p27']['branches'])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
