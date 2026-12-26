"""Fixed-source audits after lex & contrast. Analytical checks; no new model calls or fits."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
import json,math,re,os
from xml.etree import ElementTree as ET
from cue_job import TK,digest
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer

D=Path(__file__).resolve().parent
PINS={
    '同袋换义结果.json':'7b5254eb141d60623580e1790ebe298c4fa34a19cd68bc3991e59e4c0d7bba4f',
    '文字丢词复核.json':'689ed7ec5acf9798f991d00e51f6381235f92706d6bfa3cf0ec8d8512f68b2cf',
    '文字丢词程序1/output/cues.json':'4c6368958de936d212780e8185c56005b74d5932dcef88b2eefd9512044bc951',
    '原位续接/pack.json':'659791a56e3423fd14abfbcb683852047d12ef1bce1a8312ac9a41566e933ce6',
    '三套段号.tsv':'d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141',
    '前两类补取/u18.xml':'1448eced76047f9a8e1c6ceaba70a13d477c3b5485b7a31de2610f8876c3a734',
    '前两类补取/u15.xml':'6b68d23f3afeccfb34d713d0261364e2d760808118de9437a380e934d30b22ec',
    '取材/w17.xml':'da143640565ec67fe9327546364c7bb7b892d0b49c09331b3f3d5970757f7e34',
    '取材/s16.xml':'4dc3ac1d55a107db0c3c1f5b574f9898f53dc973948e3a173571893c3b3e80f6',
}
def data(name):return json.loads((D/name).read_bytes())
def norm(x):return math.sqrt(sum(z*z for z in x.values()))
def paper(name):return ET.parse(D/name)
def plain(x):return ' '.join(''.join(x.itertext()).split())
def table(t,k):
    a,=[a for a in t.findall('.//table-wrap')if a.get('id','').endswith(f't{k:03}')]
    return [[plain(z)for z in tr]for tr in a.findall('.//tr')]

def policies(rows):
    # All authors and positions count exactly as before. These new combinations are POST HOC.
    def v(r,k):return F(r['cover'][k])
    def stats(rs,policy):
        by=defaultdict(list)
        for r in rs:
            by[r['doc']].append(v(r,policy[r['gate']]))
        return sum(sum(xs)for xs in by.values()),sum(sum(xs)/len(xs)for xs in by.values())/len(by)
    for risk in [True,False]:
        rs=[r for r in rows if risk or r['i']not in [477,478]]
        d=lambda r:v(r,'H_in')-v(r,'caps_full_any')
        diff=[d(r)for r in rs]
        drops={j:sum(d(r)for r in rs if r['doc']==j)for j in {r['doc']for r in rs}}
        assert (len(rs),sum(diff))in [(637,F(11,360)),(635,F(13,180))]
        print('H-W',sum(diff),Counter((x>0)-(x<0)for x in diff),Counter((x>0)-(x<0)for x in drops.values()))
        print('by gate',{g:str(sum(d(r)for r in rs if r['gate']==g))for g in ['off','positive','zero']})
        for zero in ['caps_tail_in','H_in']:
            total,macro=stats(rs,dict(off='caps_full_any',positive='caps_tail_in',zero=zero))
            print('post hoc',len(rs),zero,str(total),round(float(total),6),round(float(macro)*100,6))
        a,b=stats(rs,dict.fromkeys(['zero','positive','off'],'H_in'))
        c,e=stats(rs,dict.fromkeys(['zero','positive','off'],'caps_full_any'))
        assert a-c==sum(diff)
        print('delete-one flips',sorted(j for j in drops if sum(diff)-drops[j]<0),
              sorted(j for j in drops if b-e<drops[j]/(33*sum(r['doc']==j for r in rs))))
    for i in (111,119,358,375,620):
        r=rows[i]
        print('hits',i,*[r['cover'][k+'_any'] for k in ['ids_full','ids_tail']])

def explain(rows,pack,tk):
    raw=data('文字丢词程序1/output/cues.json')
    for i in (111,119,358):
        d,p,_,_,_,e,*cols=raw[i]
        first,=rows[i]['choices']
        g=rows[i]['gold']
        seen=pack[d]
        t=seen['p'][p]
        ids=tk.encode(t,add_special_tokens=False).ids[:e]
        if i==358:ids=ids[-24:]
        u=Counter(ids)
        caps=[Counter(tk.encode(c,add_special_tokens=False).ids)for c in seen['f']]
        assert all(x for x in caps)
        def rank(q):
            return sorted(((sum(q[k]*c[k]for k in q)/(norm(q)*norm(c)),j)for j,c in enumerate(caps)if j!=first[0]),reverse=True)
        ranking=rank(u)
        assert all(abs(s-cols[2+int(i==358)][j])<1.e-12 for s,j in ranking)
        (hi,y),(lo,z)=ranking[:2]
        assert y==g and hi-lo>1.e-8
        term={tk.decode([k]):u[k]*(caps[g][k]/norm(caps[g])-caps[z][k]/norm(caps[z]))/norm(u)for k in u}
        assert abs(sum(term.values())-(hi-lo))<1.e-12
        moved={tk.decode([k]):rank(u-Counter({k:u[k]}))[0][1]for k in u if rank(u-Counter({k:u[k]}))[0][1]!=g}
        print('ID advantage',i,y,z,round(hi-lo,8),'changed winner after dropping all copies',moved)
        if i==111:
            assert moved[',']==12 and term[',']>hi-lo and term[' floods']<hi-lo
            print('comma and floods',term[','],term[' floods'])
        if i==119:
            assert moved[' to']==7
            print('to and space',term[' to'],term[' '])
        if i==358:assert not moved

def roles(pack,tk):
    records=data('同袋换义结果.json')['cases']
    raw=data('文字丢词程序1/output/cues.json')
    paired=both=correct=direct=0
    for case,t in records.items():
        d,p,*_=raw[int(case)]
        s=pack[d]['p'][p]
        a,b=t['roles']
        src=['from '+x+' to '+y for x,y in (a,b)]
        # Given the slot vocabulary, parse actual character sequences without the similarity scores.
        opts=set(a+b)
        noun='('+'|'.join(map(re.escape,sorted(opts)))+')'
        q=re.compile(r'from '+noun+r' to '+noun)
        text=[s,s.replace(src[0],src[1],1)]
        for j,x in enumerate(text):
            pair,=q.findall(x)
            assert pair==tuple(t['roles'][j])
            for e in t['cuts']:
                prefix=tk.decode(tk.encode(x,add_special_tokens=False).ids[:e],skip_special_tokens=False)
                assert q.findall(prefix)==[pair]
            for fmt in t['templates']:
                preds=[]
                for A,B in t['roles']:
                    item=fmt.format(A,B)
                    m=q.search(item)
                    if m:preds.append(m.groups())
                    else:
                        rev=re.findall(r'(?:ends in |outcome is )'+noun+r' and (?:starts in |the predictor is )'+noun,item)
                        assert len(rev)==1
                        preds.append(rev[0][::-1])
                assert preds[j]==pair!=preds[1-j]
                direct+=2
        for e,z in t['layers']['12']['cuts'].items():
            for scores in z['scores']:
                u,v=scores['margins']
                I=(u+v)/2
                B=(u-v)/2
                assert abs(I-abs(B)-min(u,v))<1e-12
                assert abs(I+abs(B)-max(u,v))<1e-12
                paired+=int(2*I>1e-6)
                both+=int(I>abs(B)+1e-6)
                correct+=int(u>1e-6)+int(v>1e-6)
    print('matching, both rows, single rows, slot lookup',paired,both,correct,direct)
    assert (paired,both,correct,direct)==(6,1,9,16)
    w=paper('取材/w17.xml')
    ps=w.find('.//body').findall('.//p')
    assert 'IE variable is income inequality' in plain(ps[24])
    assert 'TO is measured by the number of international visitors' in plain(ps[24])
    assert 'causality running from income inequality to tourism development' in plain(ps[43])
    rows=table(w,8)
    assert rows[1:3]==[['lnTO does not Granger cause IE','2.451','0.294'],['IE does not Granger cause lnTO','40.122','0.000']]
    assert [float(r[2]) < .05 for r in rows[1:3]]==[False,True]
    years=[int(z[0])for z in table(paper('前两类补取/u18.xml'),6)[1:]]
    assert set(years)==set(range(2008,2021)) and len(years)==13
    print('table 6',years[0],years[-1],'table 8',rows[1:3])

def repeated():
    t=paper('取材/s16.xml')
    body=t.find('.//body').findall('.//p')
    focus=body[49]
    ids=[q.get('rid')for q in focus.findall('.//xref')if q.get('ref-type')=='table']
    assert ids==['pone.0249312.t002','pone.0249312.t003']*3
    assert all(x in plain(focus)for x in ['PTW and LTA','For all socioeconomic position measures','more profound for men than women'])
    counts=Counter()
    for k in [2,3]:
        r=table(t,k)
        assert [q.rsplit('—',1)[-1]for q in r[0][1:]]==['All','Women','Men']
        assert r[1][::2]==['Crude analyses']*3
        assert all(r[2][j]=='OR [95% CI]'for j in (2,6,10))
        for ix in (13,17,21):
            assert all(r[ix+3][j]=='1'for j in (2,6,10))
            def value(i,j):return float(re.split(r'\s|\[',r[i][j])[0])
            high,medium=[[value(i,j)for j in (2,6,10)]for i in (ix+1,ix+2)]
            print(k,r[ix][0],'H/M',high,medium)
            counts['strict']+=int(high[0]>medium[0]>1)
            counts['high']+=int(high[0]>1)
            for z in (high,medium):
                counts['men larger OR']+=int(z[2]>z[1])
    assert counts==Counter({'high':6,'strict':5,'men larger OR':12})
    print(ids,counts)

if __name__=='__main__':
    assert __debug__
    for name,h in PINS.items():assert digest(D/name)==h,(name,digest(D/name),h)
    assert digest(TK)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    tk=Tokenizer.from_file(str(TK))
    tk.no_padding()
    tk.no_truncation()
    pack=data('原位续接/pack.json')
    rows=data('文字丢词复核.json')['rows']
    policies(rows)
    explain(rows,pack,tk)
    roles(pack,tk)
    repeated()
