"""Check table 3 in XML. Bound ratios on the joint box cut by the printed change."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
import argparse,re,json
from pathlib import Path
from check_values import ROOT,HERE,TAGS,ORDS,NEW,N,D,E,ZipFile,text,read,verify,fixed,sha
LEVEL=HERE/'水平'
# Table 1, real headings only. Table 3 repeats the same labels in a finer hierarchy.
LINK=[1,2,3,4,9,14,26,27,28,29,30,35,39,40,43,44,45,46,47,48,49,50,51,52,55,58,
      62,63,64,65,66,67,71]
def interval(v):return (2*v-1,2*v+1)
def sign(a,b):return int(a>0)-int(b<0)
def difference(x,y):return sign(x[0]-y[1],x[1]-y[0])
def check_xml(name,level,cells):
    p=ROOT/name; assert sha(p)==cells['sha256']
    with ZipFile(p) as z:
        book=E.fromstring(z.read('xl/workbook.xml'))
        sheets=[v.get('name') for v in book.iter(N+'sheet')]
        assert sheets[3]==level['sheet']=='Table 3'
        strings=[''.join(a.itertext()) for a in E.fromstring(z.read('xl/sharedStrings.xml'))]
        data={}
        for c in E.fromstring(z.read('xl/worksheets/sheet4.xml')).iter(N+'c'):
            v=c.findtext(N+'v');tag=c.get('t')
            if tag=='inlineStr':v=''.join(c.find(N+'is').itertext())
            if v is None:continue
            data[c.get('r')]=strings[int(v)] if tag=='s' else (v if tag in ('inlineStr','str') else D(v))
    assert data['A1']=='Table 3. Gross Domestic Product: Level and Change from Preceding Period'
    assert level['columns']==['M','N','Q'] and not level['issues']
    yr,q=int(name[:4]),int(name[5])
    for j,key in enumerate('MNQ'):
        head=[data[key+str(i)] for i in range(2,6)]
        assert head==level['headers'][j]
        assert head[0]=='Billions of chained (2017) dollars'
        assert head[1]==('Change from preceding period' if j==2 else 'Seasonally adjusted at annual rates')
        assert int(head[2])==yr-int(j==0 and q==1) and head[3].split()[0]=='Q'+str(1+(q-1-int(j==0))%4)
    assert data['B67'].strip()=='Addenda:' and not data.get('A67')
    notes=[w for k,w in data.items() if k.startswith('A') and isinstance(w,str) and 'use table 2' in w.lower()]
    assert len(notes)==1 and 'should not be used' in notes[0].lower()
    out={};counts=Counter()
    for n,lbl,label,*record in level['rows']:
        assert str(int(data[f'A{n}']))==lbl and n==5+int(lbl)+int(int(lbl)>61)
        assert text(data[f'B{n}'])==text(label),(name,lbl,data[f'B{n}'],label)
        assert len(record)==3
        for k,v in zip('MNQ',record):
            val=data.get(k+str(n))
            if isinstance(val,D):
                assert fixed(val,10)==v
                counts['num']+=1
            else:
                assert v==val
                counts['missing']+=1
        if all(type(v)==int for v in record):assert abs(record[1]-record[0]-record[2])<=1
        assert int(lbl) not in out
        out[int(lbl)]=(label,record)
    assert sorted(out)==list(range(1,73))
    assert not [k for k,v in data.items() if re.fullmatch(r'A\d+',k) and isinstance(v,D) and int(k[1:]) not in range(6,79)]
    return out,counts
def bounds(vals,printed):
    b,c,d=vals
    B,C,D0=interval(b),interval(c),interval(d)
    assert min(B+C)>0
    # Candidates consist of box corners and intersections with the two oblique lines.
    vertices=set(product(B,C))
    for r in D0:
        vertices.update((i,i+r) for i in B)
        vertices.update((j-r,j) for j in C)
    keep=[(i,j) for i,j in vertices if B[0]<=i<=B[1] and C[0]<=j<=C[1] and D0[0]<=j-i<=D0[1]]
    assert keep
    rate=[100*(F(j,i)**4-1) for i,j in keep]
    lo,hi=min(rate),max(rate)
    tight=[max(lo,F(2*printed-1,20)),min(hi,F(2*printed+1,20))]
    loose=[100*(F(j,i)**4-1) for i,j in product(B,C)]
    box=[min(loose),max(loose)]
    return [lo,hi],tight if tight[0]<=tight[1] else None,box
def record(old,new,r2,r3):
    x,y,b=bounds(old,r2);u,v,c=bounds(new,r3)
    lvl=difference(interval(new[1]),interval(old[1]))
    base=difference(interval(new[0]),interval(old[0]))
    amount=difference(interval(new[2]),interval(old[2]))
    direction=difference(u,x)
    tight=difference(v,y) if v and y else None
    rate1=difference(interval(r3),interval(r2))
    assert tight is None or not rate1 or rate1==tight
    assert tight is None or not direction or direction==tight
    return dict(old=old,new=new,rate_table=[r2,r3],rate2=[float(a) for a in x],rate3=[float(a) for a in u],
                diff=[float(u[0]-x[1]),float(u[1]-x[0])],rate_print=rate1,rate_derived=direction,
                rate_joint=tight,rate_levels=difference(c,b),base=base,level=lvl,amount=amount,
                level_ranges=[[float(i) for i in m] for m in (b,c)],
                conflict=[not y,not v],
                level_conflict=[int(q)*2+1<lo*20 or int(q)*2-1>hi*20 for (lo,hi),q in [(b,r2),(c,r3)]])
def report(rows):
    out={}
    for key in ('rate_print','rate_levels','rate_derived','rate_joint'):
        for alt in ('level','amount'):
            tab=Counter('conflict' if x[key] is None else 'unclear' if not x[key]*x[alt] else 'same' if x[key]==x[alt] else 'opposite' for x in rows)
            out[key+'_'+alt]=dict(sorted(tab.items()))
    return out
def main():
    for m in ('首查精度.json','水平前.json','水平封存.json','工作簿封存.json'):verify(m)
    values=read(HERE/'数值核对.json')['quarters']
    files=read(LEVEL/'levels.json');cards=read(ROOT/'cells.json')
    assert set(files)==set(cards) and len(files)==12
    obs={};counts=Counter();skipped=[]
    for name,obj in sorted(files.items()):
        lines,n=check_xml(name,obj,cards[name]);counts.update(n)
        old={int(x[1]):x[2] for x in cards[name]['tables'][0]['rows'] if x[1]}
        for l,i in enumerate(LINK,1):
            left=old[l];right=lines[i][0]
            assert text(left)==text(right) or (l==33 and 'Gross national product' in left and 'Gross national product' in right),(name,l,left,right)
        obs[name[:8]]=lines
    top={};diagnostic={}
    for q in NEW:
        main=top[q]={};diag=diagnostic[q]={}
        for l,i in enumerate(LINK,1):
            p,x=obs[q+'_2'][i];name,y=obs[q+'_3'][i];assert p==name
            r=[values[q][j]['items'][0].get(str(l)) for j in ['2','3']]
            if None in r or not all(type(t)==int and t>0 for t in x[:2]+y[:2]):
                skipped.append([q,l,i,name]);continue
            u=record(x,y,*r)
            if l in ORDS[0]:
                idx=ORDS[0].index(l);assert i==ORDS[1][idx];key=TAGS[idx]
                main[key]=u
            else:diag[str(l)]=dict(u,line3=i,name=name)
        assert list(main)==TAGS
    stats={}
    for key,group in [('all',top),('parts',{q:{k:v for k,v in t.items() if k!='GDP'} for q,t in top.items()}),('other',diagnostic)]:
        for label,inc in [('full',lambda q:True),('annual',lambda q:q.endswith('Q2')),('other',lambda q:not q.endswith('Q2'))]:
            a=[v for q,t in group.items() if inc(q) for v in t.values()]
            stats[key+'_'+label]=dict(n=len(a),stats=report(a))
    print(counts,'skipped',len(skipped),stats['all_full'])
    for q,t in top.items():
        print(q,[(k,v['base'],v['level'],v['rate_print'],v['rate_derived'],v['amount']) for k,v in t.items()])
    return dict(counts=dict(counts),stats=stats,top=top,diagnostic=diagnostic,skipped=skipped)
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
