"""Compare two answers to the same question on fixed article variants; no country pooling or real-world causal inference."""
from compare import HERE, D, F, sys, compare, write, load
from collect import digest
from itertools import product
def material(reload=False):
    # Cache entries identify editions. Can check without network if already downloaded.
    import fitz
    from agriculture import CACHE,get
    refs=load(HERE/'农业版本.json')['refs']
    source=[]
    for i,pg,need in [('33',32,'53,067 56,810 42,477 14,334'),('34',9,'(₦454,075) compared with female managed plots at (₦293,688)')]:
        f=CACHE/('bank'+i+'.pdf')
        r=refs[i]['bank']
        if not f.exists() and reload:
            b=get(r['url']).content
            assert digest(b)==r['sha256']
            f.write_bytes(b)
        if not f.exists():raise FileNotFoundError(f)
        assert digest(f.read_bytes())==r['sha256']
        with fitz.open(f) as doc:
            t=lambda p:' '.join(doc[p-1].get_text().split())
            assert 'Policy Research Working Paper '+('6381' if i=='33' else '6809') in t(1)
            assert need in t(pg)
            assert ('Plot Gross Value of Output (MK)/HA'in t(pg) and '25% lower for the female-managed plot sample' in t(12)) if i=='33' else 'the unadjusted gender gap observed in the North' in t(pg)
        source.append([i,pg,r['sha256']])
    return source
def verify_rounds(v):
    checks=0
    for j,r in enumerate(v['comparison'],1):
        for k in ('common','distinct'):
            for name,vals in zip(('table4','s8'),r[k]):
                a,b,c,p=[F(i)for i in vals]
                u=v['sources'][name]
                assert b+c==a and p==b/a
                for i,x,dec in zip((3,6,9,8,11),(a,b,c,100*p,100*(1-p)),(3,3,3,2,2)):
                    assert round(x,dec)==F(u[str(i)][j].strip('*%'))
                    checks+=1
    return checks
def transform(x,key):
    if key=='M':return x
    if key=='F':return x/(1-x)
    if key=='log':return -(1-x).ln()
    if key=='test':return x/(D('.05')+x)
    raise ValueError(key)
def support(city,estimate,axis):
    male,female={'Malawi':(56810,42477),'Nigeria':(454075,293688)}[city]
    # +/- half a printed unit of harvest per ha and +/- 0.0005 around each printed log gap.
    vals=[]
    for s,t,u in product([-1,1],repeat=3):
        pre=1-(D(female)+D('.5')*s)/(D(male)+D('.5')*t)
        post=1-(-(estimate+D('.0005')*u)).exp()
        vals.append(100*(transform(post,axis)-transform(pre,axis)))
    mid=100*(transform(1-(-estimate).exp(),axis)-transform(1-D(female)/male,axis))
    return [format(i,'.7f')for i in (min(vals),mid,max(vals))]
def run():
    v=compare()
    assert v==load(HERE/'同一分母.json')and verify_rounds(v)==120
    t=v['sources']
    choices={}
    for axis in ('M','F','log','test'):
        out={}
        for regime,j,place,table in [('M',1,'Malawi','table4'),('N',5,'Nigeria','table4'),('N_adjust',5,'Nigeria','s8'),('M_adjust',1,'Malawi','s8')]:
            out[regime]=support(place,D(t[table]['3'][j].strip('*')),axis)
        assert D(out['N_adjust'][2])<0<D(out['M'][0]) and D(out['M_adjust'][0])>D(out['N'][2])
        if axis=='test':assert D(out['M'][0])>D(out['N'][2])
        else:assert D(out['N'][0])>D(out['M'][2])
        choices[axis]=out
    printed={'main':[44-25,77-35],'N_adjust':[44-25,43-35]}
    assert printed=={'main':[19,42],'N_adjust':[19,8]}
    return dict(versions=printed,common_scales=choices,roundings_checked=120)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'],['--with-pdf'])
    r=run()
    if sys.argv[1]!='--check':print(material(reload=sys.argv[1]=='--with-pdf'))
    if sys.argv[1]=='--make':write(HERE/'三种口径.json',r)
    assert load(HERE/'三种口径.json')==r
    print(r)
