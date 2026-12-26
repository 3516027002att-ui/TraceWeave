"""Audit three kinds of evidence on one fixed paper. Uses no reader answers.
Read T4 counts, means and unrounded linked gaps. Only vary the five cents fields.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coupled import pay,ROOT,fmt,dump,intersect,product,project,F,combinations
from collections import Counter

I=(3,5,6,7,8)
CENTS=F(1,100)
CANDIDATES=((),('Marital',),('Marital','Children','Education'),('Income','Marital','Children','Education'))


def minimal(family):
    return sorted((tuple(sorted(s)) for s in family if all(not other<s for other in family)),
                  key=lambda a:(len(a),a))


def runs():
    results,aux=pay()
    m,n,base,one,agg,rows,compare=aux
    # Each earlier row is selected from the three possible cent gaps
    # compatible with two means printed to cents (interiors only).
    actual = tuple(int(m[i][-1]*100) for i in I)
    options = {}
    q = {}
    for i in I:
        mid = int(100*(m[i][1]-m[i][0]))
        options[i]=range(mid-1,mid+2)
        assert actual[I.index(i)] in options[i]
        for cents in range(mid-2,mid+3):
            p=one((*m[i][:2],cents*CENTS))
            assert bool(p)==(cents in options[i])
            if p:
                q[i,cents]=p
    tasks = []
    for fixed in CANDIDATES:
        anchors = [agg(rows[g],{}) for g in fixed]
        def term(i,k):
            p=q[i,k]
            if i==3 and anchors:
                p=intersect([p,*anchors])
            if not p:return None
            assert len(p)>2
            sign=1 if i==3 else -1
            return project(p,-sign*F(n[i][0],n[9][0]),sign*F(n[i][1],n[9][1]))
        bound = {(i,k):term(i,k) for i in I for k in options[i]}
        legal = {}
        for w in product(*options.values()):
            bounds=[bound[i,k] for i,k in zip(I,w)]
            if any(v is None for v in bounds):continue
            low,high=[sum(z[j] for z in bounds) for j in range(2)]
            assert low<high and high!=0 and low!=0
            legal[w]=(low,high)
        assert actual in legal
        ways = Counter(sum(a!=b for a,b in zip(actual,w)) for w in legal)
        facts = {}
        for t in [F(),F('-0.01'),F('-0.05')]:
            if legal[actual][1]>=t:continue
            changed = {w:frozenset(i for i,a,b in zip(I,actual,w) if a!=b)
                       for w,(l,h) in legal.items() if h>=t}
            def sufficient(kept):
                return all(kept & diff for diff in changed.values())
            sufficient_sets=[];partial=[]
            for a in range(len(I)+1):
                for keep in combinations(I,a):
                    v=frozenset(keep)
                    compatible=[b for w,b in legal.items() if all(w[I.index(i)]==actual[I.index(i)] for i in keep)]
                    upper=max(b[1] for b in compatible)
                    lower=min(b[0] for b in compatible)
                    # Compare the union of alternative printed values to leaving the field unobserved.
                    # Cross-check a second calculation which hides the gap rows.
                    if not fixed:
                        previous=json.loads((ROOT/'交叉约束.json').read_bytes())['hidden']['only_age'][len(partial)]
                        assert tuple(previous['keep'])==keep and [str(lower),str(upper)]==previous['exact']
                    assert (upper<t)==sufficient(v)
                    if upper<t:
                        sufficient_sets.append(v)
                    partial.append(dict(kept=keep,versions=len(compatible),high=fmt(upper),low=fmt(lower)))
            mins=minimal(sufficient_sets)
            noise=minimal(set(changed.values()))
            witness = []
            for s in mins:
                for i in s:
                    w=min((w for w,d in changed.items() if d.intersection(s)=={i}),
                           key=lambda w:(len(changed[w]),sum(abs(x-y) for x,y in zip(w,actual)),w))
                    witness.append(dict(group=s,omitted=i,cents=w,changed=sorted(changed[w]),
                                        bounds=dump(legal[w]),hi=fmt(legal[w][1])))
            occ = set.union(*(set(s) for s in mins))
            common = set.intersection(*(set(s) for s in mins))
            assert common=={s[0] for s in noise if len(s)==1}
            assert occ==set.union(*(set(s) for s in noise))
            facts[str(t)] = dict(minima=mins,minimal_changes=noise,common=sorted(common),
                     appear=sorted(occ),opposing=len(changed),positive=sum(l>t for l,h in legal.values()),witness=witness,all_subsets=partial)
        tasks.append(dict(extra=fixed,legal=len(legal),changes=dict(ways),actual_bounds=dump(legal[actual]),questions=facts))
    assert tasks[0]['questions']['0']['minima']==[(3,5,6),(3,5,7)]
    assert tasks[1]['questions']['0']['minima']==[(3,5,6),(3,5,7),(5,6,7),(5,7,8)]
    return dict(fixed=I,gap_cents=actual,options={i:list(v)for i,v in options.items()},tasks=tasks)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'],['--dry'])
    r=runs()
    for t in r['tasks']:
        print(t['extra'],t['legal'],[(k,v['minima'],v['minimal_changes'],v['opposing']) for k,v in t['questions'].items()])
    f=ROOT/'差额的证据.json'
    if sys.argv[1:]==['--make']:
        with f.open('x',encoding='utf8',newline='\n') as h:json.dump(r,h,ensure_ascii=False,indent=1)
    if sys.argv[1:]!=['--dry']:
        assert json.loads(f.read_bytes())==json.loads(json.dumps(r))
