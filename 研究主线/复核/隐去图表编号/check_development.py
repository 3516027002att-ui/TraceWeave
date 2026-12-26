"""Development-only counterexamples. No access to held-out source texts or answer files."""
from structure import *
from blind import extract,make_data,OMIT
from itertools import combinations
from copy import deepcopy
def original_xml(k):
    assert k in ('i0','t0')
    return parse((S if k=='i0' else W)/(k+'.xml'))
def record(k):
    assert k in ('i0','t0')
    for name,h in read(HERE/'独立阅读'/(k+'-交回.json'))['files'].items():
        assert sha(HERE/name)==h
    return read(HERE/'独立阅读'/k/'result.json')
def oid(k,f):
    return read(HERE/'密封'/(k+'.json'))['ids'][f].rsplit('.',1)[1]
def visible(k):return read(HERE/'匿名'/(k+'.json'))
def bus():
    doc=original_xml('t0')
    quotes=record('t0')
    _,_,obj,q,_=collect(doc)
    idx=read(HERE/'密封/t0.json')
    A=make_data('t0',doc,idx['order'])
    b=idx['order'].copy()
    b[1],b[14]=b[14],b[1]
    B=make_data('t0',doc,b)
    assert A[0]==visible('t0')==B[0] and A[1]==B[1] and A[2]!=B[2]
    assert A[0]['f'][1]==A[0]['f'][14]=='Bus shelter installed in Burgos.'
    assert oid('t0',1)=='g011' and oid('t0',14)=='g010'
    gold=[{(i,t[2]['ids'].index(j)) for i,j,ok,_ in links(q,obj) if ok} for t in [A,B]]
    assert gold[0]-gold[1]=={(11,14),(12,1)} and gold[1]-gold[0]=={(11,1),(12,14)}
    picked=[h for h in quotes if h['p'] in (11,12)]
    assert len(picked)==1 and picked[0]['f']==1 and picked[0]['p']==11
    assert picked[0]['quote'] in visible('t0')['p'][11] and picked[0]['caption']==visible('t0')['f'][1]
    return dict(same=A[0]['f'][1],actual=sorted(list(v) for v in gold[0]-gold[1]),
                swapped=sorted(list(v) for v in gold[1]-gold[0]),submitted=picked,
                exact=[sum((p['p'],p['f']) in z for p in picked)for z in gold])
def reflow(doc):
    # Just the two lists in 5.2. Keep original sequence and objects, incl. marker targets.
    copy=deepcopy(doc)
    sec=next(a for a in copy.iter('sec') if text(a.find('title')).strip().startswith('5.2 '))
    lists=list(sec.findall('list'))
    assert len(lists)==2
    for e in lists:
        ix=sec.index(e)
        assert len(e.findall('list-item'))==1 and len(e.findall('list-item/p'))==1
        p=e.find('list-item/p')
        sec.insert(ix,p);sec.remove(e)
    return copy
def farm():
    doc=original_xml('i0')
    _,ps,O,Q,start=collect(doc)
    row=record('i0')
    assert {p['p']:oid('i0',p['f']) for p in row if p['p'] in (8,9,10)}=={8:'t003',9:'t003',10:'t005'}
    targets=[(i,k[-4:]) for i,k,ok,x in links(Q,O) if ok and 8<=i<=10]
    assert targets==[(8,'t003'),(8,'t003'),(10,'t005')]
    assert Q[8].getparent()==Q[9].getparent() and Q[8].getparent()!=Q[10].getparent()
    assert Q[8].getparent().get('id')=='sec011'
    assert 'negative and significant' in text(Q[9]) and 'training' in text(Q[9])
    assert 'Tobit' in text(Q[8]) and '−0.0638' in text(Q[8]) and 'changing the estimation method' in text(Q[10])
    R=read(HERE/'密封/i0.json')['order']
    a=make_data('i0',doc,R)[0]
    assert a==visible('i0') and not any('OLS' in x for arr in a.values() for x in arr)
    wrong=deepcopy(doc)
    sites=[v for p in wrong.iter('p') if not outside(p,{'list-item'}) for v in p.iter() if 'OLS' in (v.text or '')]
    assert len(sites)==1
    sites[0].text=sites[0].text.replace('OLS','WLS')
    assert make_data('i0',wrong,R)[0]==a
    fixed=[]
    for raw,word in ((doc,'OLS'),(wrong,'WLS')):
        expanded=reflow(raw)
        assert [x.get('rid') for x in expanded.iter('xref')]==[x.get('rid') for x in raw.iter('xref')]
        _,p2,o2,w2,s2=collect(expanded)
        source=[t for t in p2 if word in text(t)]
        assert len(source)==1 and word in extract(source[0])
        # Find fixed endpoints by position relative to the original window. Endpoints can be duplicates.
        same=[p for p in p2 if text(p) in {text(p3) for p3 in ps}]
        assert list(map(text,same))==list(map(text,ps))
        original=[i for i,p in enumerate(p2) if p in same]
        whole=p2[original[start]:original[start+23]+1]
        extra=[p for p in whole if p not in same]
        assert len(extra)==2 and source[0] in extra and source[0] in w2
        assert [extract(p) for p in whole if p in same]==a['p']
        fixed.append(dict(term=word,before=len(Q),fixed_length=len(whole),fixed_method=whole.index(source[0]),
                          extra_tables=[r[-4:] for i,r,ok,_ in links(extra,o2) if ok],
                          rolling_length=len(w2),rolling_method=w2.index(source[0]),rolling_start=s2,
                          visible_original_indices=[same.index(p)-start for p in w2 if p in same],
                          omitted=[i for i in range(24) if same[start+i] not in w2]))
    def rows(t,n):
        trs=[[' '.join(text(c).split()) for c in r]for r in t.iter('tr')]
        return {r[0]:[r[n],trs[k+1][n]] for k,r in enumerate(trs[:-1]) if r[0] and not trs[k+1][0]}
    table={t.get('id')[-4:]:t for t in O}
    a=rows(table['t003'],3);b=rows(table['t005'],1)
    assert a.keys()==b.keys() and len(a)==13
    assert all(a[k][0]==b[k][0] for k in a)
    equal=[k for k in a if a[k][1]==b[k][1]]
    assert equal==['gender','inawar']
    assert a['train']==['−0.0397','(−1.64)'] and a['insur']==['−0.0638***','(−3.24)']
    assert b['insur']==['−0.0638***','(−3.21)']
    t2=[list(' '.join(text(c).split()) for c in r) for r in table['t002'].iter('tr')]
    assert sum('labor' in v for v in t2)==2 and not any('popu' in v for v in t2)
    return dict(original=targets,expanded=fixed,first=a,second=b,same_bracket=equal,
                note=' '.join(text(table['t003'].find('table-wrap-foot')).split()),
                warnings=[t for t in t2 if 'labor' in t or 'train' in t])
def check():
    verify(HERE/'材料封存.json')
    return dict(bus=bus(),farm=farm())
if __name__=='__main__':cli(check)
