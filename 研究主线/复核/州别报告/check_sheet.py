"""Independent reading of the workbook. No proposal is read by this program."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from collections import defaultdict
import json,argparse
import openpyxl
from prepare_bea import HERE,SHEET,sha,body

US="United States"
DC="District of Columbia"
X="North Carolina"
Y="Texas"
OTHER="Overseas activity2"
REGIONS=['New England','Mideast','Great Lakes','Plains','Southeast','Southwest','Rocky Mountain','Far West']


def num(v):
    assert type(v) in (int,float)
    return F(str(v))


def rate(a,b):
    return 100*((b/a)**4-1)


def intervals(a,b):
    # Integer million, nearest-million printing. Use closed outer bounds even at half units.
    h=F(1,2)
    return rate(a+h,b-h),rate(a,b),rate(a-h,b+h)


def extrema(values):
    return [[float(f(values.values())),sorted(k for k,v in values.items() if v==f(values.values()))] for f in (min,max)]


def counts(values):
    return [sum(v>0 for v in values),sum(v==0 for v in values),sum(v<0 for v in values)]


def inspect(folder):
    assert body(folder)==(HERE/'article.json').read_bytes()
    book=openpyxl.load_workbook(folder/SHEET,data_only=True)
    sheets=dict(zip(['g','g1','g2','p','c','e1','e2'],book,strict=True))
    assert [s.title for s in book]==['Table 1','Table 2','Table 2 continued','Table 3','Table 4','Table 5','Table 5 continued']
    row={}
    for k,s in sheets.items():
        start={'g':7,'c':5}.get(k,6)
        row[k]={s[f'A{i}'].value.strip():i for i in range(start,start+60)}
        assert len(row[k])==60 and set(row[k])==set(row['g'])
    def get(k,n,col):return sheets[k][col+str(row[k][n])].value
    def v(k,n,col):return num(get(k,n,col))
    def ranks(k,col):
        d={n:get(k,n,col) for n in row[k] if type(get(k,n,col)) is int}
        assert sorted(d.values())==list(range(1,51))
        return d
    gr=ranks('g','S')
    pr=ranks('p','P')
    states=sorted(gr)
    assert set(states)==set(pr)==set(row['g'])-set([US,DC,*REGIONS])
    assert sheets['g']['A67'].value==OTHER
    assert 'annualized' in sheets['g']['A69'].value and 'annualized' in sheets['p']['A68'].value
    assert 'place of work' in sheets['c']['A66'].value and 'place-of-residence' in sheets['c']['A67'].value
    assert 'dollar change' in sheets['e1']['A66'].value
    out=dict(sha=sha(folder/SHEET),row=row,states=states,regions=REGIONS,overseas=OTHER,metrics={},contributions={},components={})
    for name,k,a,b,p,r in [('real','g','M','N','R',gr),('current','g','E','F','I',None),('income','p','G','H','O',pr)]:
        values={n:v(k,n,p) for n in states}
        iv={n:intervals(v(k,n,a),v(k,n,b)) for n in row[k]}
        z={n:(max(iv[n][0],v(k,n,p)-F(1,20)),min(iv[n][2],v(k,n,p)+F(1,20))) for n in row[k]}
        bad=[n for n,(l,h) in z.items() if l>h]
        assert not bad,(name,bad)
        ties=defaultdict(list)
        for n,t in values.items():ties[str(float(t))].append(n)
        unresolved=[]; separated=[]; disagree=[]
        for u,w in combinations(states,2):
            if z[u][0]>z[w][1]:high,low=u,w
            elif z[w][0]>z[u][1]:high,low=w,u
            else:
                unresolved.append([u,w])
                continue
            if r and r[high]>r[low]:disagree.append([high,low])
            if values[high]==values[low]:separated.append([high,low])
        levels={n:dict(q2=int(v(k,n,a)),q3=int(v(k,n,b)),pct=float(v(k,n,p)),rank=r[n] if r and n in states else None,
                       rate_rounded_millions=[float(q) for q in iv[n]],rank_range=[1+sum(z[w][0]>z[n][1] for w in states if w!=n),
                       50-sum(z[w][1]<z[n][0] for w in states if w!=n)] if n in states else None) for n in row[k]}
        out['metrics'][name]=dict(display=counts(list(values.values())),sign_bounds=[sum(z[w][0]>0 for w in states),
            sum(z[w][0]<=0<=z[w][1] for w in states),sum(z[w][1]<0 for w in states)],extrema=extrema(values),levels=levels,
            apparent_ties={a:n for a,n in ties.items() if len(n)>1},separated=separated,unresolved=unresolved,disagree=disagree)
    for a in 'BCDE':
        vals={n:v('c',n,a) for n in states}
        out['components'][a]=dict(label=sheets['c'][a+'3'].value,display=counts(list(vals.values())),extrema=extrema(vals),
            dc=float(v('c',DC,a)),national=float(v('c',US,a)))
    comp={}
    for n in row['c']:
        assert v('p',n,'O')==v('c',n,'B')==v('c',n,'F')
        assert v('g',n,'R')==v('g1',n,'B')
        diff=v('p',n,'H')-v('p',n,'G')
        assert abs(diff-v('c',n,'J'))<=1
        d={k:v('c',n,k) for k in 'GHI'}
        m={k:v('c',n,k) for k in 'KLM'}
        assert abs(sum(m.values())-v('c',n,'J'))<=2
        comp[n]=dict(pct=[float(v('c',n,i)) for i in 'BCDE'],point=[float(t) for t in d.values()],
                     change=[int(v('c',n,i)) for i in 'JKLM'],lead=extrema(d)[1][1],lead_dollars=extrema(m)[1][1])
    out.update(component_rows=comp,earnings_leads=[[n for n in states if x in comp[n][key]] for x,key in [('G','lead'),('K','lead_dollars')]])
    for stem,last,numind in [('g','M',23),('e','N',24)]:
        addresses=[(stem+'1',chr(c)) for c in range(ord('C'),ord(last)+1)]+[(stem+'2',chr(c)) for c in range(ord('B'),ord('M')+1)]
        labels={k+col:sheets[k][col+'5'].value or sheets[k][col+'4'].value for k,col in addresses}
        assert len(labels)==len(set(labels.values()))==numind and all(labels.values())
        values={n:{k+col:v(k,n,col) for k,col in addresses} for n in row[stem+'1']}
        table={}
        for n,d in values.items():
            t=v(stem+'1',n,'B')
            delta=sum(d.values())-t
            assert abs(delta)<=F(len(labels)+(10 if stem=='g' else 1),200)
            seq=sorted(d,key=d.get,reverse=True)
            table[n]=dict(total=float(t),residual=float(delta),points={i:float(d[i]) for i in seq},
                signs=counts(list(d.values())),extrema=extrema(d),gap_top=float(d[seq[0]]-d[seq[1]]),
                gap_bottom=float(d[seq[-2]]-d[seq[-1]]))
        by={}
        for a in labels:
            by[a]=dict(display=counts([values[n][a] for n in states]),dc=float(values[DC][a]),
                       zero=[n for n in states if not values[n][a]],
                       min_max=[[n for n in states if a in table[n]['extrema'][j][1]] for j in range(2)])
        out['contributions'][stem]=dict(labels=labels,rows=table,by=by)
    return out


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path)
    g=a.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args()
    data=inspect(args.folder)
    for k,t in data['metrics'].items():
        print(k,t['display'],t['sign_bounds'],t['extrema'],t['unresolved'],t['disagree'],len(t['separated']))
        for n in [US,DC,X,Y,'Iowa']:print(n,t['levels'][n])
    for k,t in data['contributions'].items():
        print(k,t['rows'][US])
        for n in [X,Y]:print(n,t['rows'][n])
        for a in (['g1C','g1D','g1J'] if k=='g' else ['e1C']):print(a,t['by'][a])
    print(data['components'],list(map(len,data['earnings_leads'])))
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=1,allow_nan=False)
    if args.check:assert json.loads(args.check.read_bytes())==data
