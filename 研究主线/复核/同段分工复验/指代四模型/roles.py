"""Audit the information actually available from certain observable fields. No inference."""
from itertools import combinations,product
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,hashlib
from xml.etree.ElementTree import fromstring
from decimal import Decimal
from literal import extract,N
import build
B=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_bytes())
def optimum(rows,which):
    bag=defaultdict(Counter)
    for obs,y in rows:
        bag[obs][which(y)]+=1
    return sum(max(q.values())for q in bag.values())
def mins(cols,labels):
    # For a given source identify all inclusion-minimal position sets.
    answer=[]
    for i,y in enumerate(labels):
        others=[{j for j,c in enumerate(cols)if c[i]!=c[t]} for t,z in enumerate(labels)if y!=z]
        hs={frozenset()}
        for edge in sorted(others,key=len):
            hs={s if s&edge else s|{v} for s in hs for v in edge}
            hs={s for s in hs if not any(b<s for b in hs)}
        for s in hs:
            assert all(s&h for h in others)
            assert all(any((s&h)=={v}for h in others)for v in s)
        answer.append(sorted([sorted(s) for s in hs]))
    assert all(s==answer[0] for s in answer)
    return answer[0]
def audit(k,c):
    g=obj(B/(k+'.guard.json'))
    p=B/(k+'.input.json')
    assert digest(p)==g['files'][p.name]
    data=obj(p)
    use=[i for i,r in enumerate(c['metadata'])if r['key'][0]=='O']
    y=[extract(c['texts'][i])for i in use]
    rows=[data['ids'][i]for i in use]
    assert len(set(map(len,rows)))==1 and len(use)==8
    fields=list(zip(*rows,strict=True))
    independent={}
    for j,t in enumerate(fields):
        if len(set(t))==1:continue
        def only(col):
            return len({(c['metadata'][i][col],w)for i,w in zip(use,t)})==2
        label,=[col for col in ('order','lit_slot','paper_slot')if only(col)]
        assert len(set(t))==2
        independent[j]=label
    coordinates={v:[j for j,u in independent.items()if u==v]for v in ('order','lit_slot','paper_slot')}
    assert list(map(len,coordinates.values()))==[14,1,1]
    raw={}
    tasks={'L':lambda r:r['literature'],'P':lambda r:r['use'],'agree':lambda r:r['use']==r['literature'],
           'both':lambda r:(r['literature'],r['use'])}
    for name,how in [('all',lambda a:tuple(a)),('bag',lambda a:tuple(sorted(a))),
                     ('end',lambda a:tuple(a[-24:])),('lastbag',lambda a:tuple(sorted(a[-24:])))]:
        v=[(how(row),l)for row,l in zip(rows,y,strict=True)]
        raw[name]=[len(set(z[0]for z in v))]+[optimum(v,f) for f in tasks.values()]
    assert raw=={'all':[8,8,8,8,8],'bag':[3,4,4,8,4],'end':[4,4,4,8,4],'lastbag':[3,4,4,8,4]}
    families={u:mins(fields,[f(z)for z in y])for u,f in tasks.items()}
    assert all(len(v)==(1 if u=='agree'else 14)for u,v in families.items())
    for u,fam in families.items():
        target={'L':['order','lit_slot'],'P':['order','paper_slot'],'agree':['lit_slot','paper_slot'],'both':['order','lit_slot','paper_slot']}[u]
        assert all([independent[t] for t in s]==target for s in fam)
    forms={}
    for j,v in independent.items():
        a=[]
        for i in use:
            lo,hi=data['offsets'][i][j]
            val=c['texts'][i][lo:hi]
            if val not in a:a.append(val)
        forms[str(j)]=a
    return dict(coordinates=coordinates,forms=forms,bounds=raw,groups=families)
def continuations(c):
    # The prefix is cut at the end of the literature sentence. Take only
    # suffixes actually observed with both histories, within N,D,E,R,K.
    table=defaultdict(dict)
    for s,m in zip(c['texts'],c['metadata'],strict=True):
        if m['key'][0] not in 'NDERK':continue
        a=extract(s)
        suffix=s.split('is commonly chosen. ')[1]
        l=N.index(a['literature'])
        ref='+'+str(N.index(a['use']))if a['use']is not None else '-'+str(N.index(a['denied']))
        assert l not in table[suffix]
        table[suffix][l]=(m['key'],ref,a['reason'])
    profiles={tuple(v[i][0] for i in (0,1)):tuple(v[i][1]for i in (0,1))for v in table.values()if len(v)==2}
    assert profiles=={('R0','R1'):('+0','+1'),('N0','N1'):('+0','+1'),('D0','D1'):('-0','-1'),
                      ('E00','E10'):('+0','+0'),('E01','E11'):('+1','+1')}
    missing=[v for v in table.values() if len(v)==1]
    assert sorted(t[0] for w in missing for t in w.values())==['K0','K1']
    return dict(table=table,profiles=[list(v)for v in profiles.values()])
def paper():
    root=fromstring(build.SRC.read_bytes())
    assert root.findtext('.//article-id[@pub-id-type="doi"]')=='10.1371/journal.pone.0291651'
    body=root.find('.//body')
    pp=body.findall('.//p')
    def text(z):return ''.join(z.itertext())
    p=text(pp[27])
    assert p[300:343]==N[0] and p[77:125]==N[1]
    assert [p[i:j] for i,j in [(364,375),(391,404),(405,416),(462,475),(506,542)]]==[
        'That is why','this variable','is employed','it is assumed','the only common explanatory variable']
    # Inspect the actual displayed math, do not impute the missing term.
    eq=[text(q.find('.//{*}math')).strip()for q in pp[26].findall('.//disp-formula')]
    assert eq==['Pt=β0+β1GDPt+β2Ginit+β3FDt++β5Popt+εt',
                'GDPt=α0+α1Ginit+α2FDt+α3Tt+α4Gt+α5lt+φt',
                'Ginit=γ0+γ1GDPt+γ2GDPt2+γ3FDt+εt']
    rhs=[set(z[2:]for z in q.split('=')[1].split('+') if len(z)>2 and z[0]in 'αβγ')for q in eq]
    assert set.intersection(*rhs)=={'FDt'}
    def table(n):
        tab=body.find(f'.//table-wrap[@id="pone.0291651.t00{n}"]')
        return [[text(x)for x in row]for row in tab.findall('.//tr')]
    t1,t2,t3,t4=map(table,range(1,5))
    assert any('Private Banks Credits'in r[0]for r in t1)
    assert t2[0][1]=='Private Cr. of Banks (%GDP)' and t2[2][1]=='-0.827'
    assert t3[1]==['Private Credit of Banks (%GDP) → Gini Coefficient','2','0.011*']
    assert t3[3]==['Gini Coefficient → Private Credit of Banks (%GDP)','2','0.058**']
    assert t4[0][1:]==['Poverty','Growth','Inequality']
    common=[row for row in t4[1:]if all(v!='—'for v in row[1:])]
    assert [row[0]for row in common]==['Private Credit of Banks (%GDP)','Constant']
    assert text(pp[34])[627:683]=='The same holds for inequality and financial development.'
    assert 'does not meet' in text(pp[34])[684:806]
    assert '%5, ** statistically significant at %10'in text(pp[35])
    return dict(printed=eq,common=common,decisions=[[Decimal(row[2].strip('*'))<a for a in (Decimal('.05'),Decimal('.10'))] for row in (t3[1],t3[3])])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['save'],['check'])
    c=build.data()
    assert obj(B/'cases.json')==c
    results=dict(source=paper(),continuations=continuations(c),models={})
    for k in ['qwen','dec','bloom','smol']:
        z=audit(k,c)
        results['models'][k]=z
        print(k,z['coordinates'],z['bounds'])
    raw=(json.dumps(results,ensure_ascii=False,indent=1)+'\n').encode()
    p=B/'roles.json'
    if sys.argv[1]=='save':
        with p.open('xb')as f:f.write(raw)
    assert p.read_bytes()==raw
