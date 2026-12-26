"""Two incompatible readings of an effects table. Verify both with exact fractions."""
from check_result import *
from blind import text,parse,verify_design,collect
from fractions import Fraction as F
from itertools import product
def rounding(x,d):
    s=1 if x>=0 else -1
    return F(s*((abs(x)*10**d+F(1,2))//1),10**d)
def cell(t):
    t=t.partition('(')[0].strip()
    assert re.fullmatch(r'-?\d*\.[0-9]+',t)
    return F(t)
def decode(v):
    return tuple(F(v[s]['rational'])for s in ('left','right'))
def audit(doc,report):
    tables=doc.findall('.//body//table-wrap')
    allrows=[]
    for tab,exp in zip(tables,report['tables'],strict=True):
        assert tab.get('id')==exp['id']
        rows=[]
        for tr,row in zip(tab.xpath('.//tr'),exp['rows'],strict=True):
            raw=[]
            for item,ex in zip(tr,row['cells'],strict=True):
                assert text(item)==ex['text'] and item.tag==ex['tag']
                for h in ('rowspan','colspan'):assert int(item.get(h,'1'))==ex[h]
                raw.append(text(item))
            rows.append(raw)
        allrows.append(rows)
    assert sum(map(len,allrows))==50 and sum(len(r)for a in allrows for r in a)==205
    return allrows
def endpoints(c):
    r=F(1,2000)
    return [c-r,c+r]
def check_one(vals,result):
    A,B,D,I,T,P=vals
    assert B*D>0 and I*T>0 and P>0
    for label,x in zip(('A*B','D+I','I/T*100'),[A*B,D+I,100*I/T]):
        assert x==F(result['point_estimates'][label]['point']['rational'])
    assert rounding(100*I/T,2)==P and result['printed_IT_percentage_check']['matches_printed_P']
    # Simultaneously enumerate all 64 vertices of the Cartesian interval for each expression, not a fit.
    vertices=list(product(*[endpoints(x)for x in vals[:5]],[P-F(1,200),P+F(1,200)]))
    tests=[lambda a,b,d,i,t,p:(a*b,i),lambda a,b,d,i,t,p:(d+i,t),lambda a,b,d,i,t,p:(100*i/t,p),
           lambda a,b,d,i,t,p:(100*a*b/t,p),lambda a,b,d,i,t,p:(t*(1-p/100),d)]
    out=[]
    for test,r in zip(tests,result['interval_checks'],strict=True):
        left,right=zip(*(test(*pt)for pt in vertices))
        assert (min(left),max(left))==decode(r['lhs_interval']) and (min(right),max(right))==decode(r['rhs_interval'])
        lo=max(min(left),min(right));hi=min(max(left),max(right))
        assert r['intersection_nonempty']==(lo<=hi)
        if lo<=hi:assert (lo,hi)==decode(r['intersection'])
        else:assert r['intersection']is None
        out.append(dict(id=r['id'],left=[float(min(left)),float(max(left))],right=[float(min(right)),float(max(right))],
                   gap=str(max(F(),lo-hi)),possible=lo<=hi))
    assert all(t['possible']for t in out[:3])and not out[3]['possible']
    return out
def main():
    assert __debug__
    verify('两表逐项封存.json');verify('两表逐项前.json')
    doc=parse(verify_design()['i3'])
    rep=read('两表逐项/report.json')
    tables=audit(doc,rep);t4,t5=tables[3:]
    assert 'Standardized coefficient' in t4[0][1] and t5[0][1:4]==['Direct effects','Indirect effects','Total effects']
    assert 'Indirect Effect/ Total Effect' in text(doc.xpath('.//table-wrap')[4])
    assert 'Initial level' in t5[2][0] and 'Rate of change' in t5[6][0]
    assert all(cell(t4[u][1])==cell(t5[v][t]) for u,v,t in [(1,1,1),(2,2,2),(3,6,2),(4,3,1),(5,7,1),(6,4,1),(7,5,1)])
    out={};a=F('.0884')
    for j,entry in enumerate(rep['calculations']):
        row=t5[[2,6][j]]
        values=tuple(map(cell,[t4[1][1],t4[4+j][1],row[2],row[3],row[4],row[-1]]))
        checks=check_one(values,entry)
        b=[F('-.064'),F('.2324')][j];d=[F('-.483'),F('.3139')][j]
        i=a*b;t=d+i
        assert tuple(rounding(x,3)for x in (a,b,d,i,t))==values[:5]
        p=100*rounding(i,3)/rounding(t,3)
        assert rounding(p,2)==values[-1] and rounding(100*i/t,2)!=values[-1]
        possible={};labels=['use latent','use printed']
        for ri,rt in product([0,1],repeat=2):
            xx=rounding(i,3)if ri else i
            yy=rounding(t,3)if rt else t
            possible[str(ri)+str(rt)]=str(rounding(100*xx/yy,2))
        out[entry['path_id']]=dict(printed=list(map(str,values)),checks=checks,
            witness={k:str(x)for k,x in zip('ABDIT',(a,b,d,i,t))},percentage_using_witness=possible)
    assert out['rate_of_change']['checks'][4]['possible']==False
    _,_,_,win,_=collect(doc)
    proposals=read('独立阅读/i3/result.json')
    unmarked=[v for v in proposals if v['p']not in groups(set(map(tuple,read('truth.json')['i3'])))]
    assert sorted(v['p']for v in unmarked)==[0,6,8,10]
    evidence={}
    for n,anchor,idx in [(0,'.808',2),(6,'15.848',3),(8,'3.422',4),(10,'.232',4)]:
        v=next(z for z in unmarked if z['p']==n)
        assert read('交叉引用核验.json')['i3']['actual_objects'][v['f']]=='t%03d'%idx
        assert anchor in v['quote'] and anchor in text(win[n])
        matches=[l+1 for l,tab in enumerate(tables) if any(anchor in x for tr in tab for x in tr)]
        assert matches==([4,5]if n==10 else [])
        evidence[str(n)]=dict(anchor=anchor,proposed=idx,match=matches)
    print(evidence)
    for k,v in out.items():print(k,v['percentage_using_witness'],[e['gap']for e in v['checks']])
    writenew('两表同算核对.json',dict(paths=out,anchors=evidence))
if __name__=='__main__':main()
