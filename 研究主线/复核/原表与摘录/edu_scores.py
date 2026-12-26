"""Recheck d05 using only PLOS supplement. Output contains aggregate statistics only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_math import *
import xlrd,io,struct,math
from itertools import permutations
from collections import Counter

groups=[[1,2,4],[5,6,7,9],[3,8,10,11,12,13],[14,15,16]]
dims=['integrative','instrumental','autonomouslearning','intrinsic']
names=dims+['totalmotivation','englishproficiency']
E=F(1,10**12)

def get(z):
    by_class={}; logs={}
    for fn in z.namelist():
        if not fn.endswith(('35.xls','70.xls')):continue
        label='both' if '70.xls' in fn else 'experiment' if 'experimental' in fn else 'control'
        assert label not in by_class
        log=io.StringIO()
        book=xlrd.open_workbook(file_contents=z.read(fn),on_demand=True,logfile=log)
        sh=book.sheet_by_index(0)
        assert book.nsheets==1 and sh.ncols==46 and sh.nrows==(71 if label=='both' else 36)
        header=[s.lower()for s in sh.row_values(0)]
        assert len(set(header))==46
        by_class[label]=[dict(zip(header,sh.row_values(i)))for i in range(1,sh.nrows)]
        pos=book._sh_abs_posn[0]; records=Counter()
        while True:
            rec,n=struct.unpack_from('<HH',book.mem,pos)
            pos+=4+n
            records[rec]+=1
            assert pos<=len(book.mem)
            if rec==0xa:break
        assert records[0x809]==1
        logs[label]=dict(file=fn,columns=sh.ncols,n=sh.nrows-1,warning=log.getvalue().strip(),
                         formula_records=sum(records[x] for x in (6,0x206,0x406)))
        book.release_resources()
    for k in ['experiment','control']:
        r=by_class[k]
        g,=set(x['group']for x in r)
        assert [v for v in by_class['both'] if v['group']==g]==r
    assert len(set(x['group'] for x in by_class['both']))==2
    return by_class,logs

def whole(x):
    y=int(x); assert y==x
    return y

def load_rows(data):
    rows={}; stats={}; all_errors=[]; counts=Counter(); deltas=[]
    for lbl in ['experiment','control']:
        for period,t in [('pre','_pretest'),('post','_posttest')]:
            unit=lbl+'_'+period
            r=rows[unit]=[]
            for d in data[lbl]:
                q=[whole(d['q'+str(i)+t])for i in range(1,17)]
                assert min(q)>=1 and max(q)<=5
                scores=[mean([q[j-1]for j in g])for g in groups]
                for key,v in zip(dims,scores):
                    assert float(v)==d[key+t]
                total=mean(scores); item=mean(q); stored=d[names[4]+t]
                error=abs(F(stored)-total);all_errors.append(error)
                deltas.append(abs(float(total)-stored))
                assert error<E
                for p in permutations(range(4)):
                    v=0.0
                    for j in p:v+=float(scores[j])
                    counts[p]+=int(v/4!=stored)
                r.append(dict(items=q,values=scores+[total,F(whole(d[names[5]+t])),item],
                              stored=F(stored)))
            stats[unit]=dict(raw_sums=[int(sum(x['values'][j]*len(g) for x in r))for j,g in enumerate(groups)],
                equal_item_agreement=sum(abs(x['stored']-x['values'][6])<E for x in r),
                equal_dim_agreement=sum(abs(x['stored']-x['values'][4])<E for x in r),
                dim_exact_binary_disagreement=sum(F(float(x['values'][4]))!=x['stored'] for x in r),
                english_sum=int(sum(v['values'][5] for v in r)),
                measures={k:dict(exact=str(mean([v['values'][j]for v in r])),
                              **describe([v['values'][j] for v in r]))for j,k in enumerate(names+['equal_items'])})
    return rows,dict(by_cell=stats,maximum_error=str(max(all_errors)),max_binary_difference=max(deltas),
                     sum_order_disagreement=dict(Counter(counts.values())),
                     exact_orders=[[dims[i]for i in p]for p,m in counts.items() if not m])

def weight_proof(data):
    # Pick the first linearly independent rows without consulting their responses.
    pivots={}; subset=[]
    for i,row in enumerate(data):
        a=[F(1)]+list(map(F,row['items']))
        for j,b in sorted(pivots.items()):
            c=a[j]
            a=[v-c*w for v,w in zip(a,b)]
        if any(a):
            j=next(j for j,c in enumerate(a) if c)
            pivots[j]=[v/a[j]for v in a]
            subset.append(i)
        if len(subset)==17:break
    assert len(subset)==17
    x=[[1]+r['items']for r in data]
    b=[x[i] for i in subset]
    det,invb=inv(b)
    assert det and det.denominator==1
    # A declared 1/48 coefficient lattice allows exact recovery from a tiny interval.
    y48=[round(48*r['stored'])for r in data]
    assert all(abs(F(y,48)-r['stored'])<=E for y,r in zip(y48,data))
    cand=[dot(row,[y48[i] for i in subset])for row in invb]
    assert all(v.denominator==1 for v in cand)
    assert all(dot(u,cand)==v for u,v in zip(x,y48))
    assert cand==[0]+[next(12//len(g) for g in groups if i in g) for i in range(1,17)]
    # If not assuming a lattice, bound the distance from this candidate for all consistent weights.
    radius=[E+abs(F(y48[i],48)-data[i]['stored'])for i in subset]
    delta=[dot(list(map(abs,r)),radius)for r in invb]
    return dict(rows=len(data),rank=17,selected_prefix_length=subset[-1]+1,
                determinant=int(det),remaining=len(data)-17,
                numerators_48=[int(c)for c in cand],
                max_slope_error=float(max(delta[1:])),intercept_error=float(delta[0]))

def tests(a,rows):
    result=[]; wrong=[]; alternates=[]
    for tab in range(8,16):
        paired=tab in (10,11,14,15)
        pre,post=('control','control') if tab in (10,14) else ('experiment','experiment') if paired else ('experiment','control')
        x=rows[pre+('_pre' if paired or tab in (8,12)else '_post')]
        y=rows[post+('_pre' if tab in (8,12) else '_post')]
        def compare(j):
            p=[v['values'][j]for v in x]; q=[v['values'][j] for v in y]
            if paired:
                denom=var([l-r for l,r in zip(p,q)])
            else:denom=(var(p)+var(q))/2
            d=float(mean(p)-mean(q))/sqrt(denom)
            t=d*sqrt(len(p)/(1 if paired else 2))
            return [mean(p),sqrt(var(p)),mean(q),sqrt(var(q)),t,d]
        for j in (range(5) if tab<=11 else [5]):
            row=2+2*(j%5); offset=int(tab>=14)
            u,v=[cells(a,f'T{tab}R{row+i}') for i in (0,1)]
            observed=[c[j-offset] for c,j in [(u,4),(u,5),(v,4),(v,5),(u,6),(u,8)]]
            calc=compare(j); key=f'T{tab}R{row}'
            for nm,s,val in zip(['mean1','sd1','mean2','sd2','t','d'],observed,calc):
                lo,hi=interval(s)
                if not (lo<=val<hi):wrong.append([key,nm,s,fmt(val)])
            result.append(dict(cell=key,name=names[j],printed=observed,calculated=list(map(fmt,calc))))
            if j==4:alternates.append(dict(cell=key,using_equal_items=list(map(fmt,compare(6)))))
    assert len(result)==24
    print('24 comparisons; departures:',wrong)
    return dict(pairs=result,mismatches=wrong,equal_items=alternates)

def calc_ols(x,y):
    xt=trans(x); n,p=len(y),len(xt)
    det,xx=inv(mm(xt,x))
    assert det
    beta=[dot(r,[dot(col,y) for col in xt]) for r in xx]
    fit=[dot(r,beta) for r in x]
    e2=sum((v-f)**2 for v,f in zip(y,fit))
    ss=var(y)*(n-1); r2=1-e2/ss
    rows=[]
    for j,coef in enumerate(beta):
        se=sqrt(e2*xx[j][j]/(n-p))
        out=dict(B=fmt(coef),se=fmt(se),t=fmt(coef/se))
        if j:
            v=var(xt[j]); vif=xx[j][j]*(n-1)*v
            out.update(beta=fmt(coef*sqrt(v/var(y))),VIF=fmt(vif),tolerance=fmt(1/vif))
        rows.append(out)
    return dict(n=n,coef=rows,R2=fmt(r2),adjR2=fmt(1-(1-r2)*(n-1)/(n-p)),F=fmt((ss-e2)*(n-p)/((p-1)*e2))),beta,fit,xx

def corr(a,b):
    return (dot(a,b)-len(a)*mean(a)*mean(b))/(len(a)-1)/sqrt(var(a)*var(b))

def regression(a,data):
    # A full-rank change of coordinates can replace the focal input and preserve every fitted value.
    z=[v['values']for v in data]
    y=[v[5]for v in z]; x=[[1]+v[:4]for v in z]
    base,coef,fit,xx=calc_ols(x,y)
    shifts={}; compare=[]
    for j in range(4):
        w=[row.copy()for row in x]
        for r,v in zip(w,z):r[j+1]=v[4]
        out,b,f,zw=calc_ols(w,y)
        expect=[coef[0]]+[4*c if i==j else c-coef[j+1]for i,c in enumerate(coef[1:])]
        assert f==fit and b==expect and zw[j+1][j+1]==16*xx[j+1][j+1]
        assert out['F']==base['F'] and out['R2']==base['R2']
        assert out['coef'][j+1]['t']==base['coef'][j+1]['t']
        shifts[dims[j]]=dict(**out,fitted_equal=len(f),same_t=True,
                     same_projector='invertible mapping with inverse x_j = 4 total - sum(other three)')
    vals=trans([[r[5]]+r[:4]for r in z])
    for i in range(1,5):
        for j in range(i):
            target=cells(a,f'T16R{i+2}')[j+2]
            compare.append([f'T16R{i+2}C{j+2}',target,corr(vals[i],vals[j])])
    for i,u in enumerate(base['coef']):
        ref=cells(a,f'T17R{i+3}')
        for c,k in ((2,'B'),(3,'se'),(4,'beta'),(5,'t'),(7,'VIF'),(8,'tolerance')):
            if k in u:compare.append([f'T17R{i+3}C{c}',ref[c],u[k]])
    for row,k in ((8,'R2'),(9,'adjR2'),(10,'F')):
        s=cells(a,f'T17R{row}')[2]
        compare.append([f'T17R{row}C2',re.search(r'^F\s*\(4,\s*65\)\s*=\s*(\d+\.\d+),',s)[1] if k=='F' else s,base[k]])
    fails=[[loc,t,fmt(v)]for loc,t,v in compare if not interval(t)[0]<=v<interval(t)[1]]
    print('Table 16-17, cells tested',len(compare),'discrepancies',fails)
    print('Intrinsic replacement',shifts['intrinsic'])
    return dict(four=base,replace_with_total=shifts,corr_total_english=fmt(corr([v[4]for v in z],y)),
                printed_checks=[[loc,t,fmt(v)] for loc,t,v in compare],departures=fails)

def run():
    a=article('d05')
    assert '16 items' in a['P38'] and all(set(map(int,re.findall(r'Q(\d+)',s)))==set(g)
        for s,g in zip(a['P43'].split('The first factor')[1].split('. ')[:4],(groups[2],groups[1],groups[0],groups[3])))
    with fetch_verified('d05')as z:data,logs=get(z)
    rows,raw=load_rows(data)
    proof={k:weight_proof(rr) for k,rr in rows.items()}
    proof['common']=weight_proof(sum(rows.values(),[]))
    print('rank, max error',[(v['rank'],v['max_slope_error']) for v in proof.values()])
    print('score checks',raw['maximum_error'],raw['sum_order_disagreement'])
    return dict(logs=logs,casefolded_columns_and_values_equal=True,raw=raw,proofs=proof,comparisons=tests(a,rows),
                regression=regression(a,rows['experiment_post']+rows['control_post']))

if __name__=='__main__':execute('翻转课堂核算.json',run)
