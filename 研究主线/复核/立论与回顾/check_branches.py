"""Post-hoc separation examples for a role switch and two conditional mechanisms."""
from extract import *
from itertools import product
from fractions import Fraction as F
def branch_examples():
    verify('切分封存');verify('第一首读封存');verify('第二首读封存')
    d=load('first.json');e=load('second.json')
    orig=load('第一首读/proposal.json')['steps']
    second=load('第二首读/proposal.json')['steps']
    assert orig[1]['id']=='s2' and orig[11]['id']=='s12'
    assert '受压制的意见为假' in orig[1]['claim']
    assert orig[11]['uses'][0][0]=='s2' and '意见为真' in orig[11]['uses'][0][1]
    assert '已有' in orig[11]['claim'] or '既有' in orig[11]['claim']
    assert second[19]['id']=='s20' and '更不可能' in second[19]['claim']
    bridge=[u for u in second[19]['uses'] if u[0]=='s12']
    assert len(bridge)==1 and '无法协商' in bridge[0][1] and '阻止' not in bridge[0][1]
    # These are not extracted from the submitted quotes. Check their location independently.
    samples=[('first','2','the opinion we are endeavouring to stifle is a false opinion'),
       ('first','21','any of the received opinions may be false, let us assume them to be true'),
       ('first','26','not only the grounds of the opinion are forgotten in the absence of discussion, but too often the meaning of the opinion itself'),
       ('first','34','the received opinion may be false, and some other opinion, consequently, true'),
       ('first','34','when the conflicting doctrines, instead of being one true and the other false, share the truth between them'),
       ('second','12','Either the existence of the same passion or interest in a majority at the same time must be prevented'),
       ('second','12','having such coexistent passion or interest'),
       ('second','20','less probable that a majority of the whole will have a common motive'),
       ('second','20','or if such a common motive exists'),
       ('second','21','against the event of any one party being able to outnumber and oppress the rest'),
       ('second','21','the greater obstacles opposed to the concert and accomplishment of the secret wishes of an unjust and interested majority')]
    loc=[]
    for kind,p,q in samples:
        s=(d if kind=='first' else e)[p]
        assert s.count(q)==1,q
        a=s.index(q)
        prop=orig if kind=='first' else second
        intervals=[(s.index(h),s.index(h)+len(h)) for row in prop for i,h in row['evidence'] if p==i]
        inside=sum(any(l<=k<r for l,r in intervals) for k in range(a,a+len(q)))
        loc.append(dict(doc=kind,p=p,phrase=q,start=a,end=a+len(q),covered=inside))
    # S and R describe entire statements, not the author's beliefs.
    worlds=list(product((0,1),repeat=2))
    M={}
    for kind,pred in [('all',lambda s,r:True),('exclusive',lambda s,r:s+r<=1),
                      ('exhaustive',lambda s,r:s+r>=1),('complement',lambda s,r:s+r==1)]:
        w=[(s,r) for s,r in worlds if pred(s,r)]
        M[kind]=dict(rows=[list(v) for v in w],forward=all(s or r for s,r in w),
                    reverse=all(not(s and r) for s,r in w))
    assert [(v['forward'],v['reverse']) for v in M.values()]==[(False,False),(False,True),(True,False),(True,True)]
    # 100 possible situations. Categories: motive absent, motive alone, motive + feasible concert.
    pts={'base':(40,30,30),'formation':(70,15,15),'coordination':(40,45,15),'joint':(50,35,15)}
    T={}
    for k,(absent,alone,both) in pts.items():
        assert absent+alone+both==100
        p=F(alone+both,100);q=F(both,alone+both)
        assert p*q==F(both,100)
        T[k]=[str(p),str(q),str(p*q)]
    assert len({v[2] for k,v in T.items() if k!='base'})==1
    assert len({v[0] for k,v in T.items() if k!='base'})==3
    print('quotes',[(v['p'],v['covered'],v['end']-v['start']) for v in loc])
    return {'两处转接核对.json':dict(sites=loc,mill=M,madison=T)}
if __name__=='__main__':handle(branch_examples)
