"""Exact feasibility of text and print records with one shared vintage for each column."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json,calendar
from prepare import HERE,read,verify,MONTHS,HELD
from check_sheets import COLS
DIRS={'M':('B','C'),'R':('A','B'),'U':('A','C')}
def constraints(row,precision=True):
    sign=row['direction'];amt=F(row['amount'])*1000
    half=F(500,10**len(row['amount'].partition('.')[2]))
    assert sign in [-1,1] and amt>=0
    # A bound on sign*(x_j-x_i), independently of which edge is assigned.
    low,op,high,cl=F(0),True,None,False
    if precision:
        if row['lt']:high=amt;cl=True
        else:
            if amt-half>0:low=amt-half;op=False
            high=amt+half
    return sign,low,op,high,cl
def check(vals,checks,prec=True):
    # A tuple (b,s) denotes a <= b if s=0, a < b if s=-1.
    names='0ABC';D={(i,i):(F(0),0) for i in names}
    def edge(i,j,b,s):
        v=(b,-int(s))
        if (i,j) not in D or D[i,j]>v:D[i,j]=v
    for n,x in zip('ABC',vals):
        edge('0',n,F(x)+F(1,2),False);edge(n,'0',-F(x)+F(1,2),False)
    for how,row in checks:
        i,j=DIRS[how];sgn,l,ls,h,hs=constraints(row,prec)
        if sgn==-1:i,j=j,i
        edge(j,i,-l,ls)
        if h is not None:edge(i,j,h,hs)
    for k in names:
        for i in names:
            for j in names:
                if (i,k) in D and (k,j) in D:
                    a,b=D[i,k];c,d=D[k,j]
                    edge(i,j,a+c,b<0 or d<0)
        if any(D[i,i]<(0,0) for i in names):return False
    return True
def direct(vals,how,row,prec):
    sg,a,op,b,cl=constraints(row,prec)
    u,v=DIRS[how];x=dict(zip('ABC',vals))
    diff=sg*(x[v]-x[u])
    return (diff+1>a or diff+1==a and not op) and (b is None or diff-1<b or diff-1==b and not cl)
def status(x,y):
    return [['neither','other'],['original','both']][int(x)][int(y)]
def one(values,kind,row,prec):
    test={}
    for h in DIRS:
        ok=check(values,[(h,row)],prec)
        assert ok==direct(values,h,row,prec)
        test[h]=ok
    return dict(valid=test,swap=status(test[kind],test[{'M':'R','R':'M'}[kind]]),prior=status(test[kind],test['U']))
def intersect_b(values,checks,prec):
    # Project C-B and B-A independently onto B, then intersect the intervals with the B row.
    a,b,c=values
    lo=[(b-F(1,2),False)];hi=[(b+F(1,2),False)]
    for kind,row in checks:
        assert kind in 'MR'
        sg,l,op,h,cl=constraints(row,prec)
        if kind=='M':sg=-sg
        base=c if kind=='M' else a
        if sg>0:
            lo.append((base-F(1,2)+l,op))
            if h is not None:hi.append((base+F(1,2)+h,cl))
        else:
            hi.append((base+F(1,2)-l,op))
            if h is not None:lo.append((base-F(1,2)-h,cl))
    low,t=max(lo);high,u=min(hi,key=lambda v:(v[0],-int(v[1])))
    return low<high or (low==high and not(t or u))
def assay(rows,months,tables):
    by_month={};sums=defaultdict(Counter)
    for k in months:
        xs=tables[k];t=by_month[k]={'records':{},'joint':{}}
        loc=defaultdict(list)
        for i,row in enumerate(rows.get(k,[])):loc[row['kind']+row['col']].append(i)
        for j,label in enumerate(COLS):
            tests=['M']+(['R'] if label in 'FGIJ' else [])
            why=None
            if 'error' in xs or 'current' not in xs or not xs.get('prior_from_previous'):why='unverified'
            elif label in (xs.get('conflicts') or []):why='conflict'
            if not why:
                v=[xs['prior_from_previous'][j],xs['revised']['values'][j],xs['current']['values'][j]]
                if label in 'BC':v=[-u for u in v]
                if label in 'BCD' and min(v)<=0:why='renamed'
            ok={}
            for kind in tests:
                key=kind+label;ind=loc[key];entry=t['records'][key]={'rows':ind}
                if not why:
                    entry['ABC']=v
                    entry['diff']={'M':v[2]-v[1],'R':v[1]-v[0],'U':v[2]-v[0]}
                state=why or ('missing' if not ind else 'multiple' if len(ind)>1 else None)
                if state:entry['unavailable']=state
                else:
                    row=ok[kind]=rows[k][ind[0]]
                    for precision,mode in [(False,'sign'),(True,'amount')]:
                        entry[mode]=one(v,kind,row,precision)
                for mode in ('sign','amount'):
                    for q in ['swap']+(['prior'] if kind=='M' else []):
                        sums[kind+'.'+mode+'.'+q][state or entry[mode][q]]+=1
            if len(tests)!=2:continue
            joint=t['joint'][label]={}
            if set(ok)!={'M','R'}:
                joint['unavailable']=why or 'incomplete'
                for m in ('sign','amount'):sums['joint.'+m][joint['unavailable']]+=1
                continue
            for precision,mode in [(False,'sign'),(True,'amount')]:
                valid=[];separate=[]
                for a,b in [('M','R'),('R','M'),('U','R')]:
                    checks=[(a,ok['M']),(b,ok['R'])]
                    v1=check(v,checks,precision);v2=all(direct(v,h,r,precision) for h,r in checks)
                    assert not v1 or v2
                    if a!='U':assert v1==intersect_b(v,checks,precision)
                    valid.append(v1);separate.append(v2)
                joint[mode]=dict(valid=valid,separate=separate,swap=status(*valid[:2]),prior=status(valid[0],valid[2]))
                sums['joint.'+mode][joint[mode]['swap']]+=1
                sums['joint.'+mode+'.prior'][joint[mode]['prior']]+=1
                sums['joint.'+mode+'.changed'][str(separate!=valid)]+=1
    return dict(months=by_month,summary={q:dict(v) for q,v in sums.items()})
def main(held):
    verify('核查前.json')
    if held:
        verify('检验附件封存.json');verify('提议封存.json')
        rows=read(HERE/'文字输出.json');months=HELD;tables=read(HERE/'检验单元格.json')
    else:
        verify('文字开发封存.json')
        rows=read(HERE/'文字开发/devout.json');months=MONTHS[1:3];tables=read(HERE/'开发单元格.json')
    answer=assay(rows,months,tables)
    for key,v in answer['summary'].items():print(key,v)
    return answer
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();p.add_argument('--held',action='store_true');g=p.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path);a=p.parse_args()
    out=main(a.held)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,indent=1,ensure_ascii=False)
    if a.check:assert out==read(a.check)
