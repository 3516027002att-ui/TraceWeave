"""Construct exact integer-cent task margins in two readings of selected table cells.
No microdata are used or reconstructed. Units are sums of hourly rates, not cash earned.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coupled import pay,F,ROOT,dump,fmt,ceil,floor


def margin(a,b):
    """Two lists of strictly positive integers. Preserve both marginal totals."""
    assert sum(a)==sum(b)
    z=sum(a)
    x=[[v*w//z for w in b] for v in a]
    for i in range(len(a)):
        for j in range(len(b)):
            x[i][j]+=min(a[i]-sum(x[i]),b[j]-sum(row[j] for row in x))
    assert all(t>0 for row in x for t in row)
    assert [sum(row) for row in x]==a and list(map(sum,zip(*x)))==b
    return x


def construct(sign,n,m):
    # Total and other ages in the paper remain unchanged except for the
    # final cent digit in rows 3,6,8. All endpoints are strict.
    # column order for the pair is always men, women.
    age=[5,6,7,8,9];mar=[18,19,20]
    rates={}; h=F(1,2)
    for i in mar:
        u,v=[100*a for a in m[i][:2]]
        rates[i]=[floor(n[i][0]*(u-h))+1,ceil(n[i][1]*(v+h))-1]
    rates[3]=[sum(rates[i][j] for i in mar) for j in (0,1)]
    for i in age[:-1]:
        u,v=[100*a for a in m[i][:2]]
        if i in [5,7]:
            rates[i]=[int(n[i][0]*u)-5,ceil(n[i][1]*(v+h))-1]
        else:
            rates[i]=[ceil(n[i][0]*(u+h))-1,floor(n[i][1]*(v-h))+1]
    if sign<0:
        # Lower an earlier male average by a tiny amount to change the
        # target sign while keeping every displayed number above unchanged.
        rates[6][0]-=2000
    rates[9]=[rates[3][j]-sum(rates[i][j] for i in age[:-1]) for j in (0,1)]
    exact={};shown={}
    for i,(x,y) in rates.items():
        u,v=F(x,n[i][0]),F(y,n[i][1])
        raw=[u,v,v-u]
        exact[i]=dump(raw)
        shown[i]=[round(t) for t in raw]
        assert all(abs(a-b)<h for a,b in zip(raw,shown[i]))
        if i!=9:
            expect=[int(100*v) for v in m[i]]
            expect[2]={3:-27,6:-26,8:-15}.get(i,expect[2])
            assert shown[i]==expect,(i,shown[i],expect)
    gap=F(exact[9][2])/100
    assert sign*gap>0
    # Integer assignment counts and sum of cent rates in each age-by-marital cell.
    # Assign q or q+1 cents to each task (q below is a floor). All are positive.
    joint=[]
    for j in (0,1):
        counts=margin([n[i][j] for i in age],[n[i][j] for i in mar])
        # The two margins have different mixes of age and marital rates.
        # Splitting the summed rates proportionally supplies a joint witness.
        money=margin([rates[i][j] for i in age],[rates[i][j] for i in mar])
        assert all(300*a<=b<=600*a for u,v in zip(counts,money) for a,b in zip(u,v))
        joint.append(dict(counts=counts,sum_hourly_rates_cents=money))
    return dict(gap_dollars=str(gap),approx=fmt(gap),shown_cents=shown,exact_cents=exact,
                sum_hourly_rates_cents=rates,joint=joint)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'],['--dry'])
    _,(m,n,*_)=pay()
    versions=[construct(sign,n,m)for sign in [1,-1]]
    a,b=versions
    assert a['shown_cents']==b['shown_cents']
    # Distinct samples can agree even on all THREE rounded target entries
    # in this constructed pair (not on the publisher's disputed row).
    print([(v['approx'],v['shown_cents'][9]) for v in versions])
    dst=ROOT/'整分见证.json'
    if sys.argv[1:]==['--make']:
        with dst.open('x',encoding='utf8',newline='\n') as h:json.dump(versions,h,indent=1)
    if sys.argv[1:]!=['--dry']:assert json.loads(dst.read_bytes())==json.loads(json.dumps(versions))
