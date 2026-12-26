"""Development check on one public JATS file. Rerun --check without any model."""
from pathlib import Path
from xml.etree import ElementTree as ET
from decimal import Decimal as D, ROUND_HALF_UP
from hashlib import sha256
from itertools import combinations
import json, argparse

HERE = Path(__file__).resolve().parent
PAPER = HERE/'取材/t08.xml'
OUT = HERE/'六处同值.json'
HALF = D('.005')
CENT = D('.01')
ACTUAL = D('975.33')


def flat(x):
    return ' '.join(''.join(x.itertext()).split())


def load():
    data = PAPER.read_bytes()
    digest = sha256(data).hexdigest()
    assert digest == '4da3788aa81925cc10ffb7966085dba4db16e89d87ecc4e1b003b9cc2ab69cc1'
    r = ET.fromstring(data)
    assert flat(r.find('.//article-id[@pub-id-type="doi"]')) == '10.1371/journal.pone.0296018'
    b = r.find('.//body')
    p = list(map(flat, b.findall('.//p')))
    assert 'one experiment' in p[76] and 'average value of ten experiments' in p[77]
    assert 'randomly' in p[70] and 'random' in p[71]
    assert 'μ in the formulation (40)' in p[80]
    assert '(the passenger cost of the practical operation measure—the passenger cost of ADM) /' in p[82]
    assert 'From Experiments 1–3, 4–7 and 8–11' in p[89] and 'Experiments 12–17' in p[89]
    assert 'prefer to using ε = 0.01%' in p[89]
    eq = {flat(x.find('label')): flat(x) for x in b.findall('.//disp-formula') if x.find('label') is not None}
    assert [k for k,v in eq.items() if 'μ' in v] == ['(45)']
    assert eq['(40)'].startswith('(40)Cti=') and 'tp⋅ω+(1−ω)⋅(μ⋅cd+ctw+cti)' in eq['(45)']
    tab = {int(flat(z.find('label')).split()[1]): [[flat(x) for x in tr] for tr in z.findall('.//tr')]
           for z in b.findall('.//table-wrap')}
    assert flat(b).count(str(ACTUAL)) == 6
    cells = [(n,tr[0],i) for n,rows in tab.items() for tr in rows for i,v in enumerate(tr) if v==str(ACTUAL)]
    assert cells == [(5,'ADM',5),(6,'the customized GA',1),(7,'0.05',5),
                     (8,'1200',1),(9,'300',5),(10,'Basic scenario',4)]
    assert tab[5][1][1:] == tab[7][3][1:] == tab[9][4][1:]
    assert tab[6][4][3] == tab[10][1][5] == '175.85'
    assert tab[5][2][5] == tab[8][5][2] == '1128.09'
    return tab, dict(xml_sha256=digest, cells0=cells, printed_reference=40, explicit_mu=45)


def rate_checks(tab):
    # Positive rates. With base b fixed, r−.005 ≤ 100(1−x/b) < r+.005.
    rows = [(6,row[0],ACTUAL,D(row[1]),D(row[2])) for row in tab[6][1:4]]
    rows += [(8,key,D(x),D(b),D(r.rstrip('%'))) for key,x,b,r in tab[8][2:]]
    issues, uncertain, linked = [], [], []
    for n,key,x,b,r in rows:
        calc = 100*(1-x/b)
        if calc.quantize(CENT,rounding=ROUND_HALF_UP)!=r:
            issues.append([n,key,calc,r])
        # Strict endpoint comparisons by cross multiplication.
        if 100*(b-x-2*HALF) >= (r+HALF)*(b-HALF) or 100*(b-x+2*HALF) <= (r-HALF)*(b+HALF):
            uncertain.append([n,key,100*(1-(x+HALF)/(b-HALF)),100*(1-(x-HALF)/(b+HALF))])
        if n==6 or key=='1200':
            linked.append((b,r))
    assert len(rows)==9 and [v[1] for v in issues]==['600','900'] and [v[1] for v in uncertain]==['900']
    def interval(w):
        return max((b-w)*(1-(r+HALF)/100) for b,r in linked), min((b+w)*(1-(r-HALF)/100) for b,r in linked)
    l,h=interval(0)
    u,v=interval(HALF)
    assert (l,h,u,v)==tuple(map(D,['975.2935495','975.3981825','975.29077125','975.40178625']))
    choices=[CENT*i for i in range(int(l*100)+1,int(h*100)+1)]
    printed=[CENT*i for i in range(int((u-HALF)*100)+1,int((v+HALF)*100)+1)]
    assert choices==[D('975.30')+i*CENT for i in range(10)]
    assert printed==[D('975.29')+i*CENT for i in range(12)]
    for x in choices:
        assert all((100*(1-x/b)).quantize(CENT,rounding=ROUND_HALF_UP)==r for b,r in linked)
    return choices,dict(rates=rows, exact_issues=issues, rounded_issues=uncertain,
        exact_baselines_lower_open_upper_closed=[l,h], exact_cent_values=choices,
        rounded_baselines_both_open=[u,v], rounded_cost_prints=printed)

def arithmetic(tab,choices):
    params={k:v for k,_,v in tab[3]}
    assert params['t p']=='30(min)' and params['μ']=='0.05'
    penalty=D(1800)
    d,w,t,pct,x = map(D,tab[5][1][1:])
    mu=D(params['μ'])
    q=pct/100
    def cost(a,r):
        return penalty*r+(1-r)*(mu*d+a+t)
    plug=cost(w,q)
    assert plug==D('975.36003') and x==ACTUAL
    # Algebraic witnesses only. No claim about feasibility in the timetable.
    lo,hi=cost(w,q-HALF/100),cost(w,q+HALF/100)
    assert [v for v in choices if lo<=v<hi]==choices[2:]
    witnesses=[]
    for y in choices:
        z=D('.001')
        delta=(plug-y)/z
        runs=[(w+delta,q+z)]*5+[(w-delta,q-z)]*5
        assert min(a for a,_ in runs)>0 and all(0<r<1 for a,r in runs)
        assert sum(a for a,_ in runs)==10*w and sum(r for _,r in runs)==10*q
        assert sum(cost(a,r) for a,r in runs)==10*y
        witnesses.append([y,delta])
    return dict(at_means=plug, only_omega_rounded=[lo,hi], fixed_omega_delta='.001',
                candidate_and_wait_delta=witnesses)


def comparisons(tab,choices):
    r={row[0]:list(map(D,[row[1],row[2],row[3].rstrip('%'),row[4],row[5]]))
       for row in tab[10][1:]}
    groups=[[str(i) for i in g] for g in [range(1,4),range(4,8),range(8,12)]]
    assert list(r)==['Basic scenario']+[str(i) for i in range(1,18)]
    def increasing(group):
        for left,right in zip(group,group[1:]):
            a,b=r[left],r[right]
            assert a[:2]==b[:2]
            if not (a[2]<b[2] and a[3]<b[3] and a[4]>b[4]):
                return False
        return True
    assert all(map(increasing,groups))
    assert sum(len(g)-1 for g in groups)==8
    added=['1','Basic scenario','2','3']
    base=r['Basic scenario']
    def compare(v):
        return v-r['1'][3],r['1'][4]-base[4]
    for y in choices:
        base[3]=y
        assert increasing(added)
    base[3]=ACTUAL
    assert compare(ACTUAL)==(D('6.36'),D('164.02'))
    return dict(numbered_groups=groups, adjacent_pairs=8, added_by_reviewer=added,
                reviewer_extra_cost_seconds=[compare(y)[0] for y in choices],
                time_saved_seconds=compare(ACTUAL)[1])


def supports(choices):
    # Work at this all-equal input. One alternate digit suffices for negative witnesses.
    alt=choices[0]
    original=(ACTUAL,)*6
    assert alt!=ACTUAL
    def versions(v):
        yield (v,(v,)*6)
        for i in range(6):
            for w in choices:
                if w!=v:
                    yield (v,(v,)*i+(w,)+(v,)*(5-i))
    out={}
    for name,states in [('sync',[(v,(v,)*6) for v in choices]),
                        ('one_slip',[s for v in choices for s in versions(v)])]:
        record={'states':len(states)}
        for key in ('intended','printed','equal','cell10'):
            def target(v,row):
                return dict(intended=v,printed=row,equal=len(set(row))==1,cell10=row[-1])[key]
            masks={sum(1<<i for i,c in enumerate(row) if c!=ACTUAL) for v,row in states
                   if target(v,row)!=target(ACTUAL,original)}
            valid={s for s in range(64) if all(s&m for m in masks)}
            minimal=[s for s in valid if not any(t!=s and s&t==t for t in valid)]
            record[key]=[[i+5 for i in range(6) if s&(1<<i)] for s in sorted(minimal)]
        out[name]=record
    assert out['sync']['equal']==[[]] and len(out['sync']['printed'])==6
    assert sorted(out['one_slip']['intended'])==[list(x) for x in combinations(range(5,11),2)]
    assert out['one_slip']['cell10']==[[10]]
    assert out['one_slip']['equal']==out['one_slip']['printed']==[list(range(5,11))]
    return out


if __name__=='__main__':
    if not __debug__: raise SystemExit('requires assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['make','check'])
    args=parser.parse_args()
    tabs, info=load()
    alternatives, info['inverse']=rate_checks(tabs)
    info['cost']=arithmetic(tabs,alternatives)
    info['trends']=comparisons(tabs,alternatives)
    info['local_support_tables']=supports(alternatives)
    raw=json.dumps(info,default=str,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.command=='make':
        with OUT.open('x',encoding='utf8',newline='\n') as f: f.write(raw)
    if raw!=OUT.read_text(encoding='utf8'): raise SystemExit('mismatch')
    print('OK 6 cells, 9 rates, 10 alternatives, 8 adjacent comparisons, supports at observed print')
