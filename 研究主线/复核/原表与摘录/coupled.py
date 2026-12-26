"""Exact joint checks using published tables only. No submissions or model outputs."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import re, sys, json, hashlib
from math import ceil, floor
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent


def dump(x):
    return [str(v) for v in x]


def fmt(x):
    return f'{float(x):.9f}'


def src(k):
    folder = 'epmc' if k == 'c06' else 'plos'
    file = ROOT/folder/(k+'.xml')
    full = ROOT/'材料'/k/'full.txt'
    rows = dict(ln.split('\t',1) for ln in full.read_text('utf-8').splitlines() if '\t' in ln)
    manifest = json.loads((ROOT/'阅读前.json').read_bytes())['files']
    assert hashlib.sha256(full.read_bytes()).hexdigest() == manifest['材料/'+k+'/full.txt']
    doc = ET.parse(file).getroot()
    doi = doc.find('front/article-meta/article-id[@pub-id-type="doi"]').text
    assert doi == json.loads((ROOT/'目录.json').read_bytes())[k]['doi']
    # Preserve the publisher's row sequence. Check the raw entries used below
    # against the separately rendered article without importing its renderer.
    def table(t, indices):
        wrap, = [a for a in doc.findall('.//body//table-wrap')
                 if ''.join(a.find('label').itertext()).strip().rstrip('.') == f'Table {t}']
        z = wrap.find('.//table')
        out = {}
        for i in indices:
            tr = z.findall('.//tr')[i-1]
            col = 1
            ds = {}
            for cell in tr:
                text = ' '.join(''.join(cell.itertext()).split())
                # Raw row/col spans from previous rows are absent for the cells used here.
                if text:
                    assert ''.join(text.split()) in ''.join(rows[f'T{t}R{i}'].split()), (k,t,i,col,text)
                ds[col] = text
                col += int(cell.get('colspan',1))
            out[i] = ds
        return out
    return rows, table, dict(doi=doi,xml=hashlib.sha256(file.read_bytes()).hexdigest())


def hull(pts):
    pts = sorted(set(pts))
    if len(pts)<2:
        return pts
    def side(seq):
        q = []
        for c in seq:
            while len(q)>1:
                a,b = q[-2:]
                if (b[0]-a[0])*(c[1]-a[1]) > (b[1]-a[1])*(c[0]-a[0]):
                    break
                q.pop()
            q.append(c)
        return q[:-1]
    return side(pts)+side(reversed(pts))


def project(poly,x=1,y=0):
    vals = [x*a+y*b for a,b in poly]
    return (min(vals),max(vals))


def region(cs):
    pts = []
    for (a,b,c),(d,e,f) in combinations(cs,2):
        det = a*e-b*d
        if det:
            x,y = F(c*e-b*f,det),F(a*f-c*d,det)
            if all(i*x+j*y<=k for i,j,k in cs):
                pts.append((x,y))
    return hull(pts)


def band(a,b,v,r):
    return [(a,b,v+r),(-a,-b,-v+r)]


def planes(poly):
    assert len(poly)>=3
    lines = []
    for (a,b),(x,y) in zip(poly,poly[1:]+poly[:1]):
        p,q = y-b,a-x
        lines.append((p,q,p*a+q*b))
    assert all(p*i+q*j<=r for p,q,r in lines for i,j in poly)
    return lines


def intersect(polys):
    if any(len(p)<3 for p in polys):
        return []
    cs = sum((planes(p) for p in polys),[])
    # parallel normals with different scale are common after summing rows
    best = {}
    for i,j,b in cs:
        t = abs(i or j)
        normal = (i/t,j/t)
        best[normal] = min(best.get(normal,b/t),b/t)
    return region([(x,y,b) for (x,y),b in best.items()])


def span(poly):
    if not poly:
        return None
    p = [sum(t)/len(poly) for t in zip(*poly)]
    assert len(poly)<3 or all(i*p[0]+j*p[1]<k for i,j,k in planes(poly))
    return dict(M=list(map(fmt,project(poly))),F=list(map(fmt,project(poly,0,1))),
                F_minus_M=list(map(fmt,project(poly,-1,1))),center=dump(p),
                corners=[dump(v) for v in poly])


def pay():
    f,table,meta = src('c06')
    rows = dict(Total=[3],Age=range(5,10),Income=range(11,17),Marital=range(18,21),
                Children=range(22,25),Education=range(26,29),Race=range(30,34))
    t = table(4,range(1,34))
    assert [t[2][i] for i in range(2,8)]==['Male','Female']*3
    assert 'advertised (not actual)' in f['P30'] and '$4.88' in f['P30']
    assert '9,959 male' in f['P19'] and '12,312 female' in f['P19']
    t5 = table(5,range(4,8))
    n = {}; mean = {}; per = {}
    def money(v):
        return F(re.match(r'-?\$[0-9.]+',v)[0].replace('$',''))
    for i in sum(map(list,rows.values()),[]):
        n[i] = tuple(int(re.search('[0-9,]+',t[i][c])[0].replace(',','')) for c in (2,3))
        mean[i] = tuple(money(t[i][c]) for c in (6,7,8))
        per[i] = tuple(F(t[i][c]) for c in (4,5))
    half = F(1,200)
    total = n[3]
    assert total==(2396978,2539229) and mean[9]==(F('4.30'),F('4.43'),F('-.13'))
    def one(triple):
        x,y,z = triple
        return region(band(1,0,x,half)+band(0,1,y,half)+([] if z is None else band(-1,1,z,half)))
    def aggregate(ids,changes):
        p = [(0,0)]
        for i in ids:
            r = one(changes.get(i,mean[i]))
            a,b = (F(c,d) for c,d in zip(n[i],total))
            p = hull((x+a*u,y+b*v) for (x,y),(u,v) in product(p,r))
        return p
    def people(i,j):
        h = F(1,2) if i==3 else half
        return list(range(ceil(n[i][j]/(per[i][j]+h)),1+floor(n[i][j]/(per[i][j]-h))))
    allsets = {}; details = {}
    for key,ids in rows.items():
        counts = tuple(sum(n[i][j] for i in ids) for j in (0,1))
        centers = [sum(n[i][j]*mean[i][j] for i in ids)/counts[j] for j in (0,1)]
        bad = [i for i in ids if not one(mean[i])]
        persons = [sorted({sum(z) for z in product(*(people(i,j) for i in ids))}) for j in (0,1)]
        if counts==total:
            allsets[key] = aggregate(ids,{})
        details[key] = dict(tasks=counts,center=list(map(fmt,centers)),exact=dump(centers),
                   impossible_rows=bad,workers=persons,workers_per_row=[[people(i,j) for j in (0,1)] for i in ids],
                   simultaneous=span(allsets[key]) if counts==total else 'excluded')
    assert set(allsets)==set(rows)-{'Race'}
    assert details['Income']['workers'][0]==[9989]
    assert details['Age']['impossible_rows']==[9]
    assert all(details[key]['impossible_rows']==[] for key in rows if key!='Age')
    fixed = {k:v for k,v in allsets.items() if k!='Age'}
    base = intersect(list(fixed.values()))
    assert len(base)>=3
    def compare(corrections,without=()):
        a = aggregate(rows['Age'],corrections)
        remain = [v for k,v in fixed.items() if k not in without]
        b = intersect([a,*remain])
        return dict(changed={str(i):dump(z) for i,z in corrections.items()},
                    age=span(a),joint=span(b),strict=len(b)>=3)
    x,y,g = mean[9]
    tests = dict(as_printed=compare({}),drop_gap=compare({9:(x,y,None)}),
                 sign=compare({9:(x,y,-g)}),swap=compare({9:(y,x,g)}),
                 change_male=compare({9:(y-g,y,g)}),change_female=compare({9:(x,x+g,g)}))
    skip_income = {k:compare({9:z},('Income',))['strict'] for k,z in
                   [('sign',(x,y,-g)),('swap',(y,x,g)),('male',(y-g,y,g)),('female',(x,x+g,g))]}
    male,female = mean[3][:2]
    wtd = (male*total[0]+female*total[1])/sum(total)
    assert wtd+half<F('4.88')-half
    nonmatching = [sum(int(r[c].replace(',','')) for r in t5.values()) for c in (4,5)]
    assert tuple(nonmatching)!=total
    tests['alternative_negative'] = compare({9:(F('4.40'),F('4.27'),g)})
    tests['alternative_positive'] = compare({9:(x,y,-g),6:(F('4.95'),F('4.65'),F('-.30'))})
    assert {k for k,v in tests.items() if v['strict']} == {'swap','alternative_negative','alternative_positive'}
    assert all(v['strict'] or v['joint'] is None for v in tests.values())
    return dict(**meta,groups=details,excluding_age=span(base),tests=tests,without_income=skip_income,
                combined=fmt(wtd),combined_bounds=[fmt(wtd-half),fmt(wtd+half)],
                T5_experience=nonmatching), (mean,n,base,one,aggregate,rows,compare)


def hidden_age(aux):
    """Hide BOTH means and the gap in row 9. Only require the assignment-count identity.
    Use separate rows for a linear extremum. Double-check by projected polygons."""
    m,n,base,one,agg,rows,compare = aux
    ids = (3,5,6,7,8)
    values = {}
    for i in ids:
        for keep in (False,True):
            triple = (*m[i][:2],m[i][2] if keep else None)
            w = 1 if i==3 else -1
            values[i,keep] = project(one(triple),-w*F(n[i][0],n[9][0]),w*F(n[i][1],n[9][1]))
    def missing(B,A):
        v = hull(((x-a)*n[3][0]/n[9][0],(y-b)*n[3][1]/n[9][1])
                 for (x,y),(a,b) in product(B,A))
        assert min(project(v))>0 and min(project(v,0,1))>0
        return v
    records = []; by_set = {}
    for size in range(6):
        for kept in combinations(ids,size):
            changed = {i:(*m[i][:2],None) for i in ids if i not in kept}
            a = agg(rows['Age'][:-1],changed)
            z = missing(agg([3],changed),a)
            lower,upper = project(z,-1,1)
            assert (lower,upper)==tuple(sum(values[i,i in kept][j] for i in ids) for j in (0,1))
            assert lower<0 and upper!=0
            subset = frozenset(kept)
            by_set[subset] = (lower,upper)
            records.append(dict(keep=kept,exact=dump((lower,upper)),lo=fmt(lower),hi=fmt(upper),
                                forced_negative=upper<0))
    def minimum(t):
        ok = [s for s,(l,h) in by_set.items() if h<t]
        return [sorted(s) for s in ok if not any(t<s for t in ok)]
    assert minimum(0)==[[3,5,6],[3,5,7]]
    # For the sign task, omitting either common row loses the conclusion.
    # Report separate upper bounds under different thresholds without
    # assuming such thresholds were used in the paper.
    v = missing(base,agg(rows['Age'][:-1],{}))
    reductions = {str(i):str(values[i,False][1]-values[i,True][1]) for i in ids}
    forced = {str(t):minimum(t) for t in (F(0),-F('0.01'),-F('0.05'))}
    assert forced['-1/20']==[list(ids)]
    return dict(only_age=records,using_other_partitions=span(v),reduction=reductions,
                minimal_for_strict_upper=forced,
                evidence={str(i):dict(count=n[i],means_and_gap=dump(m[i])) for i in ids})


def gap_share():
    f,table,meta = src('c03')
    t = table(4,[1,2,3,6,8,9,11,37])
    counts = {}
    for nb,scope in [(2,'Rural'),(3,'Urban')]:
        u = table(nb,[1,2,28])
        assert scope.lower() in f['T'+str(nb)].lower()
        for c in (2,5,8):
            a,b = (int(u[28][j].replace(',','')) for j in (c,c+1))
            assert (u[2][c],u[2][c+1])==('Women','Men')
            assert a+b not in counts
            counts[a+b] = (u[1][c],scope,a,b)
    assert len(counts)==6
    assert '50 percent in Malawi' in f['P27'] and '50 percent in Malawi' in f['A1']
    assert 'endowment effect' in f['P22'] and 'structural effect' in f['P22']
    r = F(1,2000)
    results = []
    for c in range(2,8):
        country,scope,a,b = counts[int(t[37][c].replace(',',''))]
        assert (country,scope)==(t[1][c-c%2],t[2][c])
        d,e,p,s,q = (F(t[i][c].strip('*%')) for i in [3,6,8,9,11])
        assert p+q==100
        # Axes are endowment and structural components, both positive here.
        poly = region(band(1,1,d,r)+band(1,0,e,r)+band(0,1,s,r))
        assert len(poly)>=3 and min(project(poly))>0 and min(project(poly,0,1))>0
        pct = [100*x/(x+y) for x,y in poly]
        lo,hi = min(pct),max(pct)
        assert lo<p<hi
        # Strict interior of rounding bins. Boundary contacts checked separately.
        ints = [i for i in range(101) if lo<i+F(1,2) and hi>i-F(1,2)]
        if hi.denominator==2:
            assert c==5 and hi==F('32.5')
            assert all(x==e+r and y==s-r for x,y in poly if 100*x/(x+y)==hi)
            assert e==F('0.123')
        results.append(dict(country=country,scope=scope,column=c,counts=[a,b],D_E_S=dump((d,e,s)),
           loose_bounds=[fmt(100*(e-r)/(d+r)),fmt(100*(e+r)/(d-r))],
           exact=dump((lo,hi)),joint_bounds=list(map(fmt,(lo,hi))),possible_int=ints,
           printed=str(p),complement=str(100-q),percent_from_text=[81,50,83,32,70,81][c-2]))
    assert [d['possible_int'] for d in results]==[[81],[49],[82,83],[32],[70],[81]]
    assert F(results[1]['loose_bounds'][1])>F('49.5')>F(results[1]['exact'][1])
    candidates=[]
    e = F('.09113')
    for d in (F('.11049'),F('.11000')):
        assert all(abs(i-j)<r for i,j in zip((d,e,d-e),map(F,results[2]['D_E_S'])))
        candidates.append(dict(D_E_S=dump((d,e,d-e)),share=fmt(100*e/d)))
    assert F(candidates[0]['share'])<F('82.5')<F(candidates[1]['share'])
    return dict(**meta,columns=results,alternatives=candidates)


def main():
    z,aux = pay()
    print('pay',z['combined'],z['T5_experience'],{k:v['strict'] for k,v in z['tests'].items()})
    print('excluding age',{k:v for k,v in z['excluding_age'].items() if k!='corners'})
    report = {'c06':z,'hidden':hidden_age(aux),'c03':gap_share()}
    print(report['hidden']['minimal_for_strict_upper'])
    print('D=E+S',[(d['country'],d['scope'],d['joint_bounds']) for d in report['c03']['columns']])
    path = ROOT/'交叉约束.json'
    if sys.argv[1:] == ['--make']:
        with path.open('x',encoding='utf8',newline='\n') as h:
            json.dump(report,h,ensure_ascii=False,indent=1)
    if sys.argv[1:] in (['--make'],['--check']):
        assert json.loads(path.read_bytes())==json.loads(json.dumps(report))
    else:
        assert sys.argv[1:]==['--dry']

if __name__=='__main__':
    assert __debug__
    main()
