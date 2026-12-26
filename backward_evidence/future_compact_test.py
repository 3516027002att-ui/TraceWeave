"""Out-of-solver checks for the five masks, ties and literal counterexamples.
The tiny reference expands every possible supplemental set and edit jointly.
The corpus replay uses *only* the independently annotated official program.
"""
import sys,json,random,hashlib
from collections import Counter
from pathlib import Path
import future_compact as z
import future_joint as j
import future_joint_test as jt
import future_interval_audit as va
import future_verify as v
import flipworld_logic as f
import robust_cases as rc
D=Path(__file__).resolve().parent
ARMS=('dense','singles','sparse','auto')
def _decode(p,why):
    labels={i:list(a) for a,i in p.names.items()}
    return {m:{x:[labels[t] for t in u] for x,u in cuts.items()} for m,cuts in why.items()}
def proof(p,why,ans,counts,replay):
    for mode,examples in _decode(p,why).items():
        assert v.minimum_hitting(examples)==ans[mode]
        for x,e in examples.items():
            assert x&ans[mode] and 0<x<1<<p.n and (mode!='one' or len(e)<=1)
            replay(mode,x,e)
            counts['witnesses']+=1
            counts['multi']+=int(x.bit_count()>1)
def old_case(raw,n,edits,goals,counts):
    atoms=[('a','is',str(i//2),'-' if i&1 else '+') for i in range(n*2)]
    cls={str(k):(tuple(atoms[t] for t in row[:-1]),atoms[row[-1]]) for k,row in enumerate(raw)}
    cs=[f.Change(str(s),i,'test',0,k,bool(raw[s][i]&1)) for k,(s,i) in enumerate(edits)]
    qs={str(k):atoms[t] for k,t in enumerate(goals)}
    tiny(n,cls,cs,qs,atoms,[(k,t) for k,t in enumerate(raw)],counts)
def tiny(n,cls,cs,qs,atoms,grounded,counts):
    p=f.Program(cls,cs,qs)
    pair=p,rc.distinct(p)
    pairs=sum(3<<k for k in set(atoms.index(q)&~1 for q in qs.values()))
    positions={(int(c.source),c.slot):1<<k for k,c in enumerate(cs)}
    raw=[[(a,positions.get((s,t),0)) for t,a in enumerate(row)] for s,row in grounded]
    pos=sum(1<<k for k in range(0,2*n,2))
    def ok(y):return not y&(y>>1)&pos
    def rules(w):
        result=[]
        for row in raw:
            terms=[i^int(bool(b&w)) for i,b in row]
            result.append((sum(1<<a for a in set(terms[:-1])),1<<terms[-1]))
        return result
    def close(rs,e):
        while True:
            previous=e
            for body,h in rs:
                if (e&body)==body:e|=h
            if e==previous:return e
    cases=range(1<<(2*n))
    worlds=range(1<<p.n)
    ref=rules(0)
    if not ok(close(ref,0)):
        counts['conflict_excluded']+=1
        try:z.run(pair)
        except ValueError as er:assert str(er)=='initial_conflict'
        else:raise AssertionError('conflicting start accepted')
        return
    base=[close(ref,e) for e in cases]
    safe=[ok(x) for x in base]
    wrong=[[] for _ in j.NAMES]
    for w in worlds:
        rs=rules(w)
        diff=close(rs,0)^base[0]
        failures=[e for e in cases if close(rs,e)!=base[e]]
        for group,b in zip(wrong,[diff&pairs,diff,any(safe[e] and e.bit_count()<=1 for e in failures),
                        any(safe[e] for e in failures),bool(failures)]):
            if b:group.append(w)
    expected={}
    for q,group in zip(j.NAMES,wrong):
        valid=[k for k in worlds if all(x&k for x in group)]
        best=min(valid,key=lambda k:(k.bit_count(),k))
        expected[q]=best
        counts['ties']+=sum(k.bit_count()==best.bit_count() for k in valid)>1
    def replay(mode,w,inputs):
        e=sum(1<<atoms.index(tuple(a)) for a in inputs)
        assert (not e or mode!='atoms') and (mode=='any' or safe[e])
        assert close(rules(w),e)!=base[e]
    for arm in ARMS:
        got,_=z.run(pair,arm)
        assert got==expected,(arm,raw,qs,got,expected)
    got,stats,why=z.run(pair,cert=True)
    assert got==expected and len(why)==4
    proof(p,why,got,counts,replay)
    counts.update(eligible=1,cases=len(worlds)*len(cases),worlds=len(worlds),masks=len(worlds)*5,verified=(len(ARMS)+1)*5)
def shared(seed=397374,reps=1000):
    rng=random.Random(seed)
    counts=Counter()
    for run in range(reps):
        n=2 if run%4 else 1
        atoms=[(s,'is',str(u),sign) for s in ('a','b') for u in range(n) for sign in ('+','-')]
        def entity(which):return rng.choice(['a','b','someone']) if which else rng.choice(['a','b'])
        def atom(s):return (s,'is',str(rng.randrange(n)),rng.choice('+-'))
        cls={'0':((),atom('a')),'1':((),atom('b'))}
        for i in range(2,rng.randint(4,9)):
            body=[atom('someone' if i==2 else entity(True))]+[atom(entity(True)) for _ in range(rng.randrange(3))]
            h=atom(entity(any(a[0]=='someone' for a in body)))
            cls[str(i)]=tuple(body),h
        rows=[]
        positions=[]
        for k,(b,h) in cls.items():
            positions.extend((k,j) for j in range(len(b)+1))
            for s in ['a','b'] if any(a[0]=='someone' for a in b) else ['a']:
                row=[atoms.index((s,*a[1:]) if a[0]=='someone' else a) for a in (*b,h)]
                rows.append((int(k),row))
        rng.shuffle(positions)
        pos=[('2',0)]+[t for t in positions if t!=('2',0)][:rng.randrange(6)]
        cs=[f.Change(k,i,'test',0,j,False) for j,(k,i) in enumerate(pos)]
        tiny(2*n,cls,cs,{'a':rng.choice(atoms),'b':rng.choice(atoms)},atoms,rows,counts)
    return counts
def large():
    """Redundant proofs break only on an entire set of switches."""
    counts=Counter()
    for groups,degree in [(8,2),(1,32),(5,7),(3,30)]:
        a=('a','is','A','+')
        cls={'0':((),a)}
        cs=[]
        qs={}
        for m in range(groups):
            h=('a','is','target'+str(m),'+')
            qs[str(m)]=h
            for i in range(degree):
                k=str(len(cls))
                cls[k]=((a,),h)
                cs.append(f.Change(k,0,'test',0,len(cs),False))
        p=f.Program(cls,cs,qs)
        pair=p,rc.distinct(p)
        expected=sum(1<<(m*degree) for m in range(groups))
        got,w,why=z.run(pair,cert=True)
        assert set(got.values())=={expected} and w['bdds']
        for m,examples in why.items():
            assert set(examples)=={((1<<degree)-1)<<(i*degree) for i in range(groups)}
            assert all(not e for e in examples.values())
        assert z.run(pair,'auto')[0]==z.run(pair,'singles')[0]==got
        counts.update(cases=1,groups=groups,bdds=w['bdds'],nodes=w['residual_nodes'])
    return counts
def records(split):
    if split=='D1':
        extra={(x['line'],x['split']):x for x in v.records(va.MORE)}
        for i,(d,t) in enumerate(zip(v.records(va.SRC),v.records(va.TRACE),strict=True)):
            assert i==t['line'] and t['id']==d['id']
            for k,z0 in t['scopes'].items():
                yield d,extra.pop((i,k)) if 'error' in z0 else z0
        assert not extra
    elif split=='D5':
        base=iter(v.records(D/'continuation_trace.jsonl'))
        ext=iter(v.records(D/'continuation_one_trace.jsonl'))
        for k in ['delete','all']:
            for d,index in zip(v.records(v.DATA),v.records(v.INDEX),strict=True):
                assert d['id']==index['id']
                if not any(k=='all' or e[-1]=='-' for e in index['edits']):continue
                t,one=next(base),next(ext)
                assert d['id']==t['id']==one['id'] and k==t['split']==one['split']
                t['rows']['one']=one['one']
                yield d,t
        assert next(base,None) is next(ext,None) is None
    else:raise ValueError(split)
def unpack(d,row):
    cls,_,q=f.prepare(d)
    cs=[f.Change(*a[:5],a[5]=='-') for a in row['edits']]
    p=f.Program(cls,cs,q)
    return (p,rc.distinct(p)),{k:t['keep'] for k,t in row['rows'].items()}
def real(split):
    counters={k:Counter() for k in ['all','delete']}
    for i,(d,t) in enumerate(records(split)):
        pair,ref=unpack(d,t)
        p,_=pair
        counts=counters[t['split']]
        for arm in ['auto','singles','sparse']:
            got,w=z.run(pair,arm)
            assert got==ref,(arm,d['id'],got,ref)
        got,w,why=z.run(pair,cert=True)
        assert got==ref and len(why)==4,(d['id'],got,ref)
        o=v.Oracle(d,t['edits'],t['split'])
        def check(mode,x,e):o.replay('compatible' if mode=='one' else mode,x,e)
        proof(p,why,got,counts,check)
        counts.update(documents=1,edits=p.n,verified=20)
        counts.update(w)
        if i%1000==0:print(split,i,flush=True)
    return counters
def main():
    assert __debug__
    # Use exactly the first study's generator. Restore its callback immediately.
    old=jt.check
    try:
        jt.check=old_case
        rand=jt.generate()
    finally:jt.check=old
    print('original random',rand,flush=True)
    extra=shared()
    print('shared',extra,flush=True)
    bdd=large()
    print('large',bdd,flush=True)
    result=dict(random=rand,shared=extra,bdd=bdd,real={k:real(k) for k in ['D1','D5']},
                code={f:v.digest(D/(f+'.py')) for f in ['future_compact','future_compact_test','future_joint_test','future_verify']})
    print(result['real'])
    path=D/'future_compact_checks.json'
    if '--write' in sys.argv:path.write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')
    else:assert result==json.loads(path.read_text(encoding='utf8'))
if __name__=='__main__':main()
