"""Keep row, section, unit and version when matching Historical Comparisons."""
import sys,re,json,argparse
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import combinations
from prepare import HERE,verify,sha,read,norm,HELD
from check_sheets import pdf,month_pair,calendar,COLS
from check_frames import constraints
ROOT=HERE/'历史比较'
def audit_sources():
    for k in ['历史比较封存.json','历史比较前.json','文字执行前.json']:verify(k)
    urls=read(ROOT/'links.json');assert urls==read(HERE/'历史比较地址.json')
    rec=defaultdict(list);index=read(HERE/'取文/index.json')
    for t in (ROOT/'requests.jsonl').read_text(encoding='utf8').splitlines():
        r=json.loads(t);f=r['file'];rec[f].append(r)
        assert r['url']==urls[f] and ['Historical Comparisons',urls[f]] in index[f[:-4]]['assets']
    assert sorted(rec)==sorted(urls)
    for f,history in rec.items():
        good=[x for x in history if not x['error']]
        assert len(good)==1 and history[-1]==good[0];r=good[0]
        assert r['status_code']==200 and r['bytes']==(ROOT/f).stat().st_size and sha(ROOT/f)==r['sha256']
    return dict(files=len(rec),requests=sum(map(len,rec.values())),more_than_two=sum(len(v)>2 for v in rec.values()),
                errors=dict(Counter(r['error'] for v in rec.values() for r in v if r['error'])))
def load_month(m):
    with pdf.open(ROOT/(m+'.pdf')) as doc:
        assert len(doc)==1
        page=doc[0];ss=[norm(w) for w in page.get_text().splitlines() if norm(w)]
        assert 'in billions of dollars' in ss[0] and 'BOP Basis, seasonally adjusted' in ss[1]
        (y,n),(py,pn)=month_pair(m);dates=[calendar.month_name[n],str(y),calendar.month_name[pn],str(py)]
        out={}
        for ix,(typ,ft) in enumerate([('pct','Percent Change from Prior Month'),('dollar','Dollar Change from Prior Month')]):
            start=ss.index(dates[0],0 if ix==0 else prev+1);prev=start
            assert ss[start:start+4]==dates,(m,ss[start:start+4])
            s=' '.join(ss[start+4:start+7]);assert s==ft,(m,s)
            i=ss.index('Goods and Services',start+4);g=ss.index('Goods (BOP Basis)',i)
            res=out[typ]={}
            for first,cols in [(i,'BEH'),(g,'CFI')]:
                vals=first+1
                for name,col in zip(('Balance','Exports','Imports'),cols):
                    h=ss.index(name,vals)
                    v=ss[h+1:h+4];assert all(re.fullmatch(r'-?[0-9,]+\.\d',x) for x in v),(m,v)
                    res[col]=dict(group=ss[first],name=name,lines=[h,h+4],values=v)
                    vals=h+4
        for k in 'BEHCFI':assert out['pct'][k]['values'][:2]==out['dollar'][k]['values'][:2]
        return out
def feasible(old,new,obs):
    # Solve inequalities a*x+b*y <= c. x and y are positive levels in millions.
    # Every polygon is bounded. Each strict face must have a vertex off that face.
    plane=[(1,0,F(old)+F(1,2),False),(-1,0,-F(old)+F(1,2),False),
           (0,1,F(new)+F(1,2),False),(0,-1,-F(new)+F(1,2),False)]
    for extras in obs:plane.extend(extras)
    def vertices():
        for (a,b,c,_),(u,v,w,_) in combinations(plane,2):
            det=a*v-u*b
            if not det:continue
            x,y=F(c*v-w*b)/det,F(a*w-u*c)/det
            if all(A*x+B*y<=C for A,B,C,S in plane):yield x,y
    pts=set(vertices())
    if not pts:return False
    x=sum(x for x,y in pts)/len(pts);y=sum(y for x,y in pts)/len(pts)
    return all(A*x+B*y<C if S else A*x+B*y<=C for A,B,C,S in plane)
def tests(old,new,col,t,word):
    sign=-1 if col in 'BC' else 1
    val=[F(z.replace(',','')) for z in t['dollar'][col]['values']]
    c,v,d=[w*sign*1000 for w in val];pct=F(t['pct'][col]['values'][2])
    assert min(c,v,old,new)>0
    levels=[(1,0,v+50,False),(-1,0,50-v,False),(0,1,c+50,False),(0,-1,50-c,False)]
    dollars=[(-1,1,d+50,False),(1,-1,50-d,False)]
    ratio=[(-(100+pct+F(1,20)),100,0,False),(100+pct-F(1,20),-100,0,False)]
    base=[]
    if word:
        s,l,ls,h,hs=constraints(word)
        base=[(s,-s,-l,ls),(-s,s,h,hs)]
    blocks=dict(text=[base],levels=[levels],dollar=[dollars],pct=[ratio],
         no_dollar=[base,levels,ratio],all=[base,levels,ratio,dollars],historical=[levels,ratio,dollars])
    res={k:feasible(old,new,u) for k,u in blocks.items()}
    assert res['dollar']==(abs(new-old-d)<=51)
    assert res['levels']==(abs(v-old)<=F(101,2) and abs(c-new)<=F(101,2))
    assert res['pct']==(100*(F(2*new-1,2*old+1)-1)<=pct+F(1,20) and 100*(F(2*new+1,2*old-1)-1)>=pct-F(1,20))
    return res
def audit():
    receipts=audit_sources();frames=read(HERE/'首读两基准.json')['months'];props=read(HERE/'文字输出.json')
    rows=[];summary=defaultdict(Counter)
    for m in HELD:
        t=load_month(m)
        for col in 'BEHCFI':
            rec=frames[m]['records']['M'+col]
            a,b,c=rec['ABC'];word=props[m][rec['rows'][0]] if len(rec['rows'])==1 else None
            orig=tests(b,c,col,t,word);prior=tests(a,c,col,t,word)
            if word:
                assert [orig['text'],prior['text']]==[rec['amount']['valid'][k] for k in ['M','U']]
            keep={k:''.join(u for u,h in [('M',orig),('U',prior)] if h[k]) for k in orig}
            for key,z in keep.items():
                if word or key in ['dollar','levels','pct','historical']:summary[key][z or 'none']+=1
            if word and keep['text']=='MU':
                print(m,col,keep)
                for key,z in keep.items():summary['ambiguous.'+key][z or 'none']+=1
            if not orig['historical']:print('!! source discrepancy',m,col,orig)
            rows.append(dict(month=m,col=col,ABC=[a,b,c],text=word is not None,dollar=t['dollar'][col],pct=t['pct'][col],held=keep))
    print(receipts,{k:dict(v) for k,v in summary.items()})
    return dict(receipts=receipts,rows=rows,summary={k:dict(v) for k,v in summary.items()})
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path);a=p.parse_args()
    out=audit()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
