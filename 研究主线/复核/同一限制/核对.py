"""离线开发检查。只对已说明的解释验算，不从关键词判断作者是否有新意。"""
import hashlib
import json
import sys
from itertools import combinations, product
from pathlib import Path
from tempfile import gettempdir

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R))


def subsets(xs):
    for n in range(len(xs)+1):
        for subset in combinations(xs, n):
            yield frozenset(subset)


def audit_support():
    # 具体记录为“上榜需不暂停”或“上榜需不退出”。反向说法与相应原句同步。
    readings = (("暂停则不能上榜", "想上榜就别暂停"),
                ("退出则不能上榜", "想上榜就别退出"))
    def known(obs):
        return all(any(a[i]!=b[i] for i in obs) for a,b in combinations(readings,2))
    U = frozenset(range(2))
    small = [sorted(S) for S in subsets(U) if known(S) and all(not known(S-{i}) for i in S)]
    lost = [sorted(D) for D in subsets(U) if not known(U-D)]
    assert small == [[0],[1]] and lost == [[0,1]]
    # 三种旧任务，分别要求两个字段都给齐、任一、(0 且 1) 或 2。
    records = []
    for family, mult in [(((0,1),),(2,3)),(((0,),(1,)),(2,3)),(((0,1),(2,)),(2,2,2))]:
        groups = [i for i,m in enumerate(mult) for _ in range(m)]
        codes = list(product((0,1),repeat=len(mult)))
        def acceptable(x):
            return any(all(x[i] for i in req) for req in family)
        def can_answer(S):
            return all(acceptable(x) for x in codes if all(x[groups[j]] for j in S))
        U=frozenset(range(len(groups)))
        need=[S for S in subsets(U) if can_answer(S) and all(not can_answer(S-{j})for j in S)]
        kill=min(len(D)for D in subsets(U)if not can_answer(U-D))
        from math import prod
        assert len(need)==sum(prod(mult[i]for i in m)for m in family)
        assert min(map(len,need))==min(map(len,family))
        assert kill==min(sum(mult[i]for i in D)for D in subsets(range(len(mult)))if all(D.intersection(m)for m in family))
        records.append(dict(sets=family,copies=mult,need=len(need),minread=min(map(len,need)),erase=kill))
    return dict(minimal=small,destructive=lost,versions=readings,extra=records)


def rules():
    space=set(product((0,1),repeat=2))  # 暂停、上榜
    first={(p,l)for p,l in space if not p or not l}
    second={(p,l)for p,l in space if not l or not p}
    wrong={(p,l)for p,l in space if p or l}
    assert first==second and first-wrong=={(0,0)}
    assert all(first & S == second & S for S in subsets(space))
    return dict(allowed=sorted(first),added=sorted(first-second),strengthening_removes=sorted(first-wrong))


def source(path):
    from check_huwen_gaps import anthology
    from check_huwen_roles import SOURCE,DIGEST
    ps,_=anthology(path)
    def hits(i,item):
        return [[j,j+len(item)] for j in range(len(ps[i]))if ps[i].startswith(item,j)]
    topic='輸入學說時應該注意那發生這種學說的時勢情形'
    again='所以我說輸入學說時，應該注意那發生這種學說的時勢情形'
    middle='單有一個藥方，或僅僅加上一個病名，是沒有什麼大用的'
    assert len(hits(89,topic))==len(hits(89,again))==len(hits(89,middle))==1
    assert again.removeprefix('所以我說').replace('，','')==topic
    a,b=hits(89,topic)[0]
    c,d=hits(89,again)[0]
    assert b<hits(89,middle)[0][0]<c and ps[89][d:]=='。'
    assert all(middle in s and topic in s.replace('，','') for s in (ps[89][b:],ps[89][:c]))
    assert middle not in ps[89][:b]+ps[89][c:]
    refs={79:['臨症須知','驗方新編'],86:['輸入學說和思潮的事業'],87:['臨症須知','驗方新編'],
          88:['若要用這種參考的材料','不能不做一些輸入的事業'],89:[topic,middle,again]}
    loc={i:{s:hits(i,s)for s in strings}for i,strings in refs.items()}
    assert all(v for part in loc.values()for v in part.values())
    return dict(source=SOURCE,paragraph_sha256=DIGEST,positions=loc)


def noise():
    path=R/'比较接收'/'text.json'
    line=json.loads(path.read_bytes())['text'][31]
    assert 'Both quadratic trends are negative, so in fact it is the standard filters' in line
    grid=set(product(range(-3,4),repeat=2))
    D={(a,b)for a,b in grid if b>a}
    C={(a,b)for a,b in grid if max(0,-a)>max(0,-b)}
    N={(a,b)for a,b in grid if max(a,b)<0}
    assert D&N==C&N and (1,2) in D-C and not C-D
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),p=31,grid=len(grid),
                negative=len(N),disagree_negative=len((C^D)&N),disagree_all=sorted(C^D))


if __name__=='__main__':
    assert __debug__
    html=Path(sys.argv[1]) if len(sys.argv)>1 else Path(gettempdir())/'openo1_theory_huwen_20261219.html'
    obj=dict(rules=rules(),support=audit_support(),noise=noise(),anthology=source(html))
    path=HERE/'核对.json'
    data=json.dumps(obj,indent=2,ensure_ascii=False)+'\n'
    if path.exists():assert path.read_text(encoding='utf8')==data
    else:
        with path.open('x',encoding='utf8')as f:f.write(data)
    print(obj['rules'],obj['support']['extra'],obj['noise'],obj['anthology']['positions'][89])
