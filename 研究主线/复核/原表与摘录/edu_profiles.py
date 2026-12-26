"""Published profile counts, table contrasts, and GPA analyses. Aggregate output only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_math import *
from collections import Counter
from itertools import product
import csv,io,fitz

pairs=[(0,1),(0,2),(1,2)]
indicators=['PASS','intrinsic','extrinsic','amotivation','academic_adaptation']

def text_and_data():
    with fetch_verified('d00')as z:
        with fitz.open(stream=z.read("CodeBook.pdf.pdf"),filetype="pdf") as f:
            t=' '.join((' '.join(p.get_text() for p in f)).split())
        r=csv.DictReader(io.StringIO(z.read('DataSet.xlsx.csv').decode('utf-8-sig')),delimiter=';')
        raw=list(r)
    assert len(raw)==len({v['ID']for v in raw})==284
    names=['X1_Gender','X2_Age','Υ2_GPA','Year_of_Study','Final_3_kMean','PASS_SCORE',
           'Μ1_AMS_EAG_Score','Μ2_AMS_EXP_Score','AMS_ELK_Score','Υ1_SACQ_Academic_Adaptation']
    assert r.fieldnames==names+['ID']
    check=['0 Male 108 38,0% 1 Female 176 62,0%', 'Valid 282 Missing 2',
           'Valid 232 Missing 52', 'Mean 7,5574 Standard Deviation ,94721',
           'Mean 6,33 Standard Deviation 59,127','76 26,8%', '107 37,7%', '101 35,6%',
           'Student Adaptation to College (SACQ total score)','Mean 141,3345 Standard Deviation 23,58004']
    assert all(v in t for v in check)
    def num(s):return F(s.strip().replace(',','.')) if s.strip()else None
    data=[]
    for v in raw:
        gender,age,gpa,year,g,*vv=[v[k]for k in names]
        k=int(re.match(r'Cluster ([123]):',g)[1])-1
        data.append(dict(group=k,year=int(year),age=int(age),sex=gender,gpa=num(gpa),measures=list(map(num,vv))))
    return data,dict(fields=names,codebook=check)

def hit(v,s):
    lo,hi=interval(s)
    return lo<=v<hi

def table(a):
    assert all(s in a['T3N']for s in ['Bonferroni','first and the second','first and the third','second and the third'])
    expected=[]
    for i,name in enumerate(indicators):
        row=cells(a,'T3R'+str(i+2))
        means,sd=zip(*[re.fullmatch(r'([.\d]+) \(([.\d]+)\)',row[k]).groups() for k in (2,3,4)])
        diffs=[norm(row[k])for k in (5,6,7)]
        def diff_ok(x,y,z):
            l1,h1=interval(x);l2,h2=interval(y);l3,h3=interval(z)
            return max(l1-h2,l3)<min(h1-l2,h3)
        # Same x1,x2,x3 for all cells: check feasibility by difference constraints.
        def feasible(m,d):
            n=4;edges=[]
            for v,(i,j)in zip(m+d,[(0,3),(1,3),(2,3)]+pairs):
                if v is None: continue
                lo,hi=interval(v);edges.extend([(i,j,hi),(j,i,-lo)])
            dist=[F(0)]*n
            for step in range(n):
                old=dist.copy()
                for i,j,w in edges:dist[i]=min(dist[i],dist[j]+w)
                if old==dist:return True
            return False
        for n,((u,v),t) in enumerate(zip(pairs,diffs)):
            # Independently compare the pair to feasibility with the other differences hidden.
            assert diff_ok(means[u],means[v],t)==feasible(list(means),[s if j==n else None for j,s in enumerate(diffs)])
        expected.append(dict(name=name,means=means,sds=sd,diffs=diffs,
            raw_mean_intervals_by_pair=[diff_ok(means[i],means[j],v)for (i,j),v in zip(pairs,diffs)],
            raw_means_joint_closed=feasible(list(means),diffs),
            contrasts_joint_closed=feasible([None]*3,diffs)))
    return expected

def evaluate(means,expected):
    out=[]
    for name,z,ref in zip(indicators,means,expected,strict=True):
        d=[z[i]-z[j] for i,j in pairs]
        out.append(dict(name=name,means=list(map(fmt,z)),contrasts=list(map(fmt,d)),
                        hits=[hit(v,s) for v,s in zip(d,ref['diffs'])]))
    return dict(items=out,hits_first_four=sum(sum(n['hits']) for n in out[:4]))

def group(rows):
    return [[r for r in rows if r['group']==i]for i in range(3)]

def raw_check(data,ref):
    by=group(data)
    m=[[mean([r['measures'][j]for r in g])for g in by]for j in range(5)]
    sd=[[sqrt(var([r['measures'][j]for r in g]))for g in by]for j in range(5)]
    out=evaluate(m,ref); out['n']=list(map(len,by))
    for row,vs,s,rr in zip(out['items'],m,sd,ref):
        row['sds']=list(map(fmt,s))
        row['match_means']=[hit(v,t)for v,t in zip(vs,rr['means'])]
        row['match_sds']=[hit(v,t)for v,t in zip(s,rr['sds'])]
    # Necessary overlap for a common affine scale, using the means alone.
    scale=[]
    for i,j in pairs:
        a,b=interval(ref[4]['means'][i]); c,d=interval(ref[4]['means'][j])
        delta=m[4][i]-m[4][j]
        assert delta>0
        scale.append(((a-d)/delta,(b-c)/delta))
    out['adaptation_possible_scale']=[[fmt(v)for v in s]for s in scale]
    out['common_scale_not_excluded']=max(v[0]for v in scale)<=min(v[1]for v in scale)
    return out

def adjusted(data,ref,scheme):
    def level(v):
        return min(v,5) if scheme=='five' else v
    levels=sorted(set(level(r['year'])for r in data))
    x=[[1,int(r['group']==1),int(r['group']==2)]+[int(level(r['year'])==l) for l in levels[1:]]for r in data]
    z=[r['measures']for r in data]
    xt=trans(x)
    det,b=inv(mm(xt,x))
    out=dict(n=len(x),levels=levels)
    if det:
        beta=mm(b,mm(xt,z))
        est=[[u+mean([0]+c[3:])+v for v in [0,c[1],c[2]]] for c in trans(beta)for u in [c[0]]]
        out['main_effects']=evaluate(est,ref)
    by=group(data)
    cell=[[list(trans([r['measures']for r in g if level(r['year'])==l]))for l in levels]for g in by]
    out['empty_cells']=sum(not v for g in cell for v in g)
    if not out['empty_cells']:
        m=[[mean([mean(c[j])for c in s])for s in cell]for j in range(5)]
        out['equal_cells']=evaluate(m,ref)
    return out

def leave_one(data,ref):
    by=group(data); results=[]; common=[]; combinations_by_group=[]
    high_precision=set(); exact_four=set(); other_years=0
    sums=[[sum(r['measures'][j]for r in g) for g in by] for j in range(5)]
    for k,g in enumerate(by):
        values=[]
        for r in g:
            m=[[(v-(r['measures'][j] if i==k else 0))/(len(by[i])-int(i==k))for i,v in enumerate(s)]
                for j,s in enumerate(sums)]
            fit=evaluate(m,ref)
            n=fit['hits_first_four']
            values.append(n)
            if n==12:
                common.append(k+1)
                other_years+=int(r['year']!=999)
                exact_four.add(tuple(a-b for s in m[:4] for a,b in [(s[0],s[1]),(s[0],s[2]),(s[1],s[2])]))
                high_precision.add(tuple(F(round(1000*(s[i]-s[j])),1000) for s in m[:4]for i,j in pairs))
        combinations_by_group.append(dict(group_excluded_from=k+1,n=len(g),hit_histogram=dict(Counter(values))))
        results+=values
    return dict(common=common,max=max(results),by_group=combinations_by_group,
                distinct_exact=len(exact_four),distinct_at_3dp=len(high_precision),other_years=other_years)

def gpa_check(a,data):
    info=load('学生画像图2来源.json'); assert info['sha256']==sha((ROOT/'学生画像图2.png').read_bytes())
    assert 'pone.0335913.g002' in info['uri']
    figure=[('7.557','0.947',232,'100.0'),('7.981','0.830',59,'25.4'),(None,None,90,'38.8'),('7.100','0.977',83,'35.8')]
    text=re.findall(r'M = ([0-9.]+); SD = ([0-9.]+)\)',a['P41'])
    assert len(text)==3
    yes=[r for r in data if r['gpa'] is not None]; groups=group(yes)
    z=[r['gpa'] for r in yes]; within=F(0)
    result=[]
    for j,(rows,(u,v,n,p)) in enumerate(zip([yes]+groups,figure)):
        values=[r['gpa']for r in rows];mu=mean(values);sd=sqrt(var(values))
        assert n==len(values) and hit(F(n*100,len(z)),p)
        result.append(dict(node=j,**describe(values),figure=[u,v,n,p],
            matches=[hit(mu,u)if u else None,hit(sd,v)if v else None]))
        if j:
            within+=var(values)*(n-1)
            tm,ts=text[j-1]; result[-1].update(text=[tm,ts],text_matches=[hit(mu,tm),hit(sd,ts)])
    total=var(z)*(len(z)-1)
    f=(total-within)*(len(z)-3)/(2*within)
    print('GPA',result,fmt(f))
    return dict(source=info['sha256'],nodes=result,F=fmt(f),F_figure='19.210',F_matches=hit(f,'19.210'),
                df=[2,len(z)-3],missing=len(data)-len(z))

def run():
    a=article('d00'); data,meta=text_and_data(); ref=table(a)
    assert '36.2%' in a['P20'] and '36.2%' in a['A1'] and '1, Male' in a['T1R3']
    age=[r['age']for r in data]
    year=[r['year']for r in data]
    demographics=dict(n=len(data),sex=dict(Counter(r['sex']for r in data)),
        solutions={p:[i for i in range(285) if hit(F(i*100,284),p)]for p in ('36.2','38.0','63.4','62.0')},
        age_all=describe(age),age_18_28=describe([x for x in age if 18<=x<=28]),
        year_including_999=describe(year),year_999=year.count(999),
        year_without_999=describe([v for v in year if v!=999]),
        adaptation=describe([r['measures'][4]for r in data]))
    valid=[r for r in data if r['year']!=999]
    sets=dict(all=data,gpa=[r for r in data if r['gpa']is not None],year_no999=valid)
    raw={k:raw_check(v,ref)for k,v in sets.items()}
    adjust={k:adjusted(v,ref,s)for k,v,s in [('all_codes',data,'all'),('valid_codes',valid,'all'),('year_5plus',valid,'five')]}
    loo=leave_one(data,ref)
    print('demographics',demographics,'raw',raw['all'],'loo',loo)
    print('alternative rows',[(k,v['hits_first_four'])for k,v in raw.items()])
    print('adjusted',[(k,v['empty_cells'],v.get('main_effects',{}).get('hits_first_four'),v.get('equal_cells',{}).get('hits_first_four')) for k,v in adjust.items()])
    return dict(metadata=meta,demographics=demographics,table=ref,subsets=raw,adjusted=adjust,
                omit_one=loo,GPA=gpa_check(a,data))

if __name__=='__main__':execute('学生画像核算复核.json',run)
