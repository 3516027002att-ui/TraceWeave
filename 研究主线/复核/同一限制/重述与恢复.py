"""既定解释下的反例核算，不调用模型，不读取未揭晓材料。"""
from itertools import product
from fractions import Fraction
from pathlib import Path
import json

def repetitions():
    result={}
    for n in range(1,4):
        trials=correct=0
        for state,guess in product(range(2),repeat=2):
            for seen in product(range(2),repeat=n):
                answer=state if any(seen) else guess
                trials+=1
                correct+=answer==state
        value=Fraction(correct,trials)
        assert value==1-Fraction(1,2**(n+1))
        result[n]=[correct,trials,str(value)]
    return result

def qualifications():
    space=set(product(range(2),repeat=4))
    tests={
        '规则':lambda p,l,q,a:not (p and l),
        '劝告':lambda p,l,q,a:not l or not p,
        '定义':lambda p,l,q,a:q==int(not p),
        '暂停取消资格':lambda p,l,q,a:not p or not q,
        '这项':lambda p,l,q,a:not l or q,
        '另项':lambda p,l,q,a:not l or a,
    }
    def eligible(*labels):
        return {t for t in space if all(tests[k](*t)for k in labels)}
    def project(rows,n=2):return {r[:n]for r in rows}
    rule=eligible('规则')
    assert rule==eligible('劝告')==eligible('规则','劝告')
    assert project(rule)==project(eligible('规则','定义','这项'))==project(eligible('暂停取消资格','这项'))
    assert project(space)==project(eligible('暂停取消资格'))==project(eligible('这项'))==project(eligible('暂停取消资格','另项'))
    assert project(space)-project(rule)=={(1,1)}
    assert project(eligible('规则','这项'))==project(rule)
    assert project(rule,3)-project(eligible('规则','这项'),3)=={(0,1,0)}
    return {'暂停与上榜':sorted(project(rule)),'这换另后多出的组合':sorted(project(space)-project(rule)),
            '审核运用后排除的暂停上榜通过三元组':sorted(project(rule,3)-project(eligible('规则','这项'),3))}

def continuation():
    subsets=[{v for v in (0,1)if flags[v]}for flags in product(range(2),repeat=2)]
    out=[]
    for h in subsets:
        witnesses=[(sorted(r),sorted(s))for r,s in product(subsets,repeat=2)
                   if bool(r)==bool(s) and bool(r&h)!=bool(s&h)]
        assert bool(witnesses)==(len(h)==1)
        out.append([sorted(h),len(witnesses)])
    for r,s in product(subsets,repeat=2):
        assert all(bool(r&h)==bool(s&h) for h in subsets)==(r==s)
    return out

def payment():
    safe=[{0},{1},{0,1}]
    n=bad=0
    for o0,o1 in product((0,1),repeat=2):
        for s0,s1 in product(safe,repeat=2):
            possible=[t for t in product((0,1),repeat=2) if t[o0]in s0 and t[o1]in s1]
            assert (not possible)==(o0==o1 and not(s0&s1))
            bad+=not possible;n+=1
    assert n==36 and bad==4
    return {'设置':n,'逐项策略数':4,'无安全策略':bad}

if __name__=='__main__':
    assert __debug__
    record=dict(重复= repetitions(),共同资格=qualifications(),后用=continuation(),支付=payment())
    data=json.dumps(record,ensure_ascii=False,indent=2)+'\n'
    path=Path(__file__).with_suffix('.json')
    if path.exists():assert path.read_text(encoding='utf8')==data
    else:
        with path.open('x',encoding='utf8')as f:f.write(data)
    print(record)
