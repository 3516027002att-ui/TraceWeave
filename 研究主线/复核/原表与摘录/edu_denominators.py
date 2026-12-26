"""Does the same admissible record selection satisfy a second set of checks?"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_profiles import text_and_data,group,table,evaluate,pairs,hit
from edu_math import *
from math import ceil
from collections import Counter
from itertools import product

def dimensions(a):
    # Pooled response count p, residual d.f. e and hypothesis rank h. Invert both Pillai rows.
    rows=[tuple(cells(a,f'T2R{i}')[c]for c in (3,4))for i in range(2,6)]
    cand=[]
    for t in (0,2):
        (vl,vh),(fl,fh)=map(interval,rows[t])
        entries={}
        for p in range(1,285):
            for h in range(1,285):
                m=max(p,h);s=min(p,h)
                lb=p-s+m*fl*(s-vh)/vh
                if lb>284:break
                ub=p-s+m*fh*(s-vl)/vl
                for e in range(max(p,ceil(lb)),min(284,int(ub))+1):
                    if s==1:
                        # Lambda=1-V if there is only one root
                        ll,lh=interval(rows[t+1][0])
                        if ll>1-vl or lh<1-vh:continue
                    entries.setdefault((p,e),[]).append(h)
        cand.append(entries)
    joint=[(p,e,h,k)for p,e in cand[0].keys() & cand[1].keys()
            for h,k in product(cand[0][p,e],cand[1][p,e])]
    assert joint==[(5,263,2,8)]
    p,e,h,k=joint[0]
    anchors=[]
    for j,w in enumerate((h,k)):
        f=F(rows[j*2][1]);s=min(p,w);m=max(p,w)
        V=f*m*s/(e-p+s+m*f)
        df1=p*w
        b=sqrt((df1**2-4)/(p*p+w*w-5))
        df2=b*(e-(p-w+1)/2)-(df1-2)/2
        ff=rows[2*j+1][1]
        if j==0:assert ff=='40.026^(a)'
        W=(1+df1*float(ff.removesuffix('^(a)'))/df2)**(-b)
        assert hit(V,rows[2*j][0]) and hit(W,rows[2*j+1][0])
        assert 1-float(V)<W<(1-float(V)/s)**s
        anchors.append(dict(p=p,e=e,h=w,V=fmt(V),Lambda=fmt(W),
                            Pillai_df=[df1,s*(e-p+s)],Wilks_df=[df1,fmt(df2)]))
    return dict(printed=rows,candidates_before_second_row=sorted([p,e,h] for (p,e),grp in cand[0].items() for h in grp),
                joint=joint,centres=anchors)

def admissible_years(a):
    s=[cells(a,f'T1R{r}')[3].rstrip('%')for r in range(5,10)]
    assert all(x+'%' in a['P21'] for x in s)
    allowed=[]
    for n in range(1,285):
        # Only one integer can fit a displayed percentage when the denominator is <=284.
        counts=[ceil(n*interval(t)[0]/100) for t in s]
        if sum(counts)==n and all(hit(F(v*100,n),t)for t,v in zip(s,counts)):
            allowed.append([n,counts])
    return allowed

def branches(data,ref,a):
    s=admissible_years(a);assert len(s)==1
    answer=load('学生画像核算复核.json')
    by=group(data)
    totals=[[sum(r['measures'][j]for r in g)for g in by] for j in range(5)]
    match=[]
    for i,z in enumerate(data):
        k=z['group']
        mus=[[(v-(z['measures'][j] if k==g else 0))/(len(by[g])-int(g==k))
            for g,v in enumerate(col)]for j,col in enumerate(totals)]
        res=evaluate(mus,ref)
        if res['hits_first_four']==12:match.append(i)
    assert len(match)==len(answer['omit_one']['common'])==3
    header=[int(re.search(r'n = (\d+)',cells(a,'T3R1')[j])[1])for j in [2,3,4]]
    summary=Counter()
    # Alternatives grouped, never identify the record or its particular year.
    def state(rows):
        levels=set(v['year']for v in rows)
        n=len(rows);nine=len(levels)==9
        counts=[sum(min(v['year'],5)==k for v in rows)for k in range(1,6)]
        ncell=len(set((v['group'],v['year']) for v in rows))
        peers=[len(g)for g in group(rows)]
        active=[v for v in rows if v['year']!=999]
        active_df=len(active)-len(set((v['group'],v['year'])for v in active))
        return (n,tuple(peers),peers==header,999 in levels,counts==s[0][1] and n==s[0][0],
                  len(levels),ncell,n-ncell,active_df)
    def rec(s,count):
        return dict(n=s[0],groups=s[1],same_header=s[2],includes_999=s[3],matches_year_binned_all_high=s[4],
                    raw_levels=s[5],occupied_cells=s[6],df_saturated=s[7],df_excluding_999=s[8],number=count)
    for i in match:
        remaining=[v for j,v in enumerate(data) if i!=j]
        summary[state(remaining)]+=1
    signature=[rec(q,c)for q,c in sorted(summary.items())]
    valid=[r for r in data if r['year']!=999]
    # A fixed, literal use of every year code including 999 can have the same residual df.
    observed=rec(state(data),1)
    dropped=rec(state(valid),1)
    print(s,header,signature,observed,dropped)
    return dict(printed_header=header,bins=s,drop_one_matching_12=signature,
                full=observed,drop_999=dropped,
                matches_header_among_12=sum(c for q,c in summary.items() if q[2]),
                combined_matches=sum(c for q,c in summary.items()if q[4] and q[5]==9 and q[7]==263))

def gpa():
    rec=load('学生画像核算复核.json')['GPA']; n=rec['nodes']
    assert rec['df']==[2,229]
    s0,s1,_,s3=[r['figure'][1]for r in n]
    a,b,c=[r['figure'][2] for r in n[1:]]
    s2=n[2]['text'][1]
    # within variance = (N-1)sd0² / (1 + (k-1) F / (N-k)).
    f1,f2=interval(rec['F_figure'])
    lo,hi=interval(s0)
    lw=231*lo*lo/(1+2*f2/229)
    hw=231*hi*hi/(1+2*f1/229)
    l1,h1=interval(s1)
    def sd_bounds(sknown,known,unknown):
        l,h=interval(sknown)
        return [fmt(sqrt(v/(unknown-1)))for v in (lw-(a-1)*h1*h1-(known-1)*h*h,hw-(a-1)*l1*l1-(known-1)*l*l)]
    s3_bounds=sd_bounds(s2,b,c)
    s2_bounds=sd_bounds(s3,c,b)
    # Construct witnesses using the exact mean constraints and exact F. With node 2 blank either SD3 is possible.
    m,m1,m3=map(F,['7.5574','7.9807','7.1004'])
    assert all(hit(v,n[i]['figure'][0])for i,v in zip([0,1,3],[m,m1,m3]))
    m2=(232*m-a*m1-c*m3)/b
    between=a*(m1-m)**2+b*(m2-m)**2+c*(m3-m)**2
    within=between*229/(2*F(rec['F_figure']))
    sd0=sqrt((within+between)/231)
    assert hit(sd0,s0) and hit(m2,n[2]['text'][0])
    print('mean witness',fmt(m2), 'root SD',sd0)
    possible=[]
    for x in (s3,n[3]['text'][1]):
        sd2=sqrt((within-(a-1)*F(s1)**2-(c-1)*F(x)**2)/(b-1))
        assert all(0<mu-d and mu+d<10 for mu,d in ((m1,F(s1)),(m2,sd2),(m3,F(x))))
        possible.append(dict(sd3=x,sd2=fmt(sd2),matches_text_sd2=hit(sd2,s2)))
    assert [r['matches_text_sd2']for r in possible]==[False,True]
    assert s3_bounds[0]>float(interval(s3)[1])
    print('bounds',s3_bounds,s2_bounds,'example',possible)
    return dict(sd3_with_text_sd2=s3_bounds,sd2_with_figure_sd3=s2_bounds,
                figure_except_sd3=dict(means=list(map(str,[m,m1,m2,m3])),within=str(within),
                  between=str(between),root_sd=fmt(sd0),matches=hit(sd0,s0),choices=possible))

def run():
    a=article('d00')
    data,_=text_and_data()
    d=dimensions(a);print('degrees',d)
    return dict(before=sha((ROOT/'年级与差额联查前.md').read_bytes()),dimensions=d,
                records=branches(data,table(a),a),gpa=gpa())
if __name__=='__main__':execute('年级与差额.json',run)
