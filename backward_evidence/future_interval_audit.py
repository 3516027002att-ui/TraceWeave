"""Offline upper and lower certificates. Reads official representations only.
No solver, production parser, BDD, heuristic, training or tokenizer imports.
An upper-bound branch packs *inputs*, never a table of all edited programs.
"""
from collections import Counter
from pathlib import Path
from itertools import chain
from statistics import median
import json,sys,tempfile
import future_verify as v

HERE=Path(__file__).resolve().parent
SRC=Path(tempfile.gettempdir())/'openo1-proofext-181233-ba19'/'OWA-depth-1-meta-test.jsonl'
TRACE=HERE/'future_confirm_trace.jsonl'
MORE=HERE/'future_rescue_trace.jsonl'
REPORT=HERE/'future_interval_results.json'
MODES=('given','atoms','one','compatible','any')
def read_bits(values):
    while values:
        x=values&-values
        yield x
        values^=x
def literals(row):
    return [(a.bit_length()-1,b.bit_length()-1,x) for a,b,x in row]
def unrolled(o,mask):
    """Every possible body of a potentially changed clause, both directions."""
    out={0}
    for cols,row in o.program:
        if not mask&cols:continue
        bodies={0}
        for a,b,t in row[:-1]:
            options=(a,b) if t&mask else (a,)
            bodies={z|atom for z in bodies for atom in options}
        out.update(bodies)
    return sorted(out)
def question_bits(doc,o):
    mask=0
    for q in doc['questions'].values():
        [literal]=v.ATOM.findall(q['representation'])
        index=o.ids.get(literal[:3])
        if index is None:
            assert q['answer']=='Unknown'
            continue
        pair=3<<(2*index)
        mask|=pair
        pos=1<<(2*index+int(literal[3]=='-'))
        x=o.original[0]
        status=(1 if x&pos else 0)+(2 if x&(pos^pair) else 0)
        assert q['answer']==('Unknown',True,False,'Conflict')[status]
    return mask

def certify(o,mode,keep,observe):
    """Lower and upper closures enclose every completion of the free signs.
    Split one sign globally when the interval cannot settle all observed atoms.
    Inputs with no possible disagreement are removed from descendants.
    """
    n=2*len(o.ids)
    free=((1<<o.n)-1)^keep
    if mode in ('given','atoms'):inputs=[0]
    elif mode=='one':inputs=[0]+[1<<t for t in range(n)]
    else:inputs=unrolled(o,free)
    if mode in ('compatible','one'):
        inputs=[z for z in inputs if v.consistent(o.reference(z),o.positive)]
    assert inputs[0]==0 and o.valid
    if mode!='given':observe=(1<<n)-1
    observe=[b.bit_length()-1 for b in read_bits(observe)]
    seeds=[0]*n
    reference=[0]*n
    for i,z in enumerate(inputs):
        for a in read_bits(z):seeds[a.bit_length()-1]|=1<<i
        for a in read_bits(o.reference(z)):reference[a.bit_length()-1]|=1<<i
    allinputs=(1<<len(inputs))-1
    clauses=[literals(t) for m,t in o.program]
    stats=Counter(inputs=len(inputs),edits_free=free.bit_count())
    def visit(todo,zero,open_inputs,depth):
        # zero is the set already assigned to the opposite polarity.
        stats['nodes']+=1
        stats['max_depth']=max(stats['max_depth'],depth)
        stats['input_nodes']+=open_inputs.bit_count()
        if stats['nodes']>1000000:raise RuntimeError('upper proof node limit')
        lo=[u&open_inputs for u in seeds]
        hi=lo.copy()
        again=True
        while again:
            again=False
            for cl in clauses:
                stats['scans']+=1
                low=high=open_inputs
                for a,b,s in cl[:-1]:
                    if s&todo:
                        low&=lo[a]&lo[b]
                        high&=hi[a]|hi[b]
                    else:
                        i=b if s&zero else a
                        low&=lo[i]
                        high&=hi[i]
                    if not high:break
                if not high:continue
                a,b,s=cl[-1]
                if s&todo:
                    if high&~hi[a] or high&~hi[b]:
                        hi[a]|=high
                        hi[b]|=high
                        again=True
                else:
                    i=b if s&zero else a
                    if low&~lo[i] or high&~hi[i]:
                        lo[i]|=low
                        hi[i]|=high
                        again=True
        pending=0
        wanted=set()
        for i in observe:
            x=reference[i]&open_inputs
            assert not (lo[i]&~x or x&~hi[i]),(mode,keep,todo,zero,i,'certain violation')
            if lo[i]!=hi[i]:
                pending|=lo[i]^hi[i]
                wanted.add(i)
        if not pending:return
        # Choose an edit in a disputed conclusion's ancestors. The choice is
        # a scheduling heuristic only. Other free bits stay free in both sons.
        assert todo
        visited=set()
        choices=Counter()
        while wanted and not choices:
            frontier=set()
            for cl in clauses:
                a,b,s=cl[-1]
                if s&todo:
                    if a not in wanted and b not in wanted:continue
                    choices[s]+=1
                elif (b if s&zero else a) not in wanted:continue
                for a,b,s in cl[:-1]:
                    if s&todo:
                        choices[s]+=1
                        frontier.update((a,b))
                    else:frontier.add(b if s&zero else a)
            visited.update(wanted)
            wanted=frontier-visited
        split=max(choices,key=choices.get) if choices else todo&-todo
        assert split&todo and split.bit_count()==1
        visit(todo^split,zero,pending,depth+1)
        visit(todo^split,zero|split,pending,depth+1)
    visit(free,0,allinputs,0)
    return stats

def verify(doc,rec):
    assert doc['id']==rec['id']
    o=v.Oracle(doc,rec['edits'],rec['split'])
    assert o.valid
    obs=question_bits(doc,o)
    checks={}
    sizes=[]
    for mode in MODES:
        d=rec['rows'][mode]
        keep=d['keep']
        sizes.append(keep.bit_count())
        cuts=d['cuts']
        inputs=d.get('inputs',{})
        assert set(inputs)<=set(map(str,cuts)) and len(set(cuts))==len(cuts)
        assert 0<=keep<1<<o.n
        for m in cuts:
            assert type(m) is int and m<1<<o.n and m&keep
            e=inputs.get(str(m),[])
            if mode=='given':
                assert not e
                altered=v.close(v.instantiate(o.program,m))
                assert (altered^o.original[0])&obs
            else:
                if mode=='one':assert len(e)<=1
                o.replay('compatible' if mode=='one' else mode,m,e)
        assert v.minimum_hitting(cuts)==keep,(doc['id'],mode,'invalid lower certificate')
        result=certify(o,mode,keep,obs)
        result.update(documents=1,cuts=len(cuts),branched=int(result['nodes']>1))
        checks[mode]=result
    assert sizes==sorted(sizes)
    return checks

def audit():
    assert __debug__
    assert v.digest(SRC)=='380bad7c88f5b02ad91b06fbaa4c47a1ea6fe02d6c7841c5bc41f5623a680bab'
    assert v.digest(TRACE)=='1974471205f36e5a378c7664f2dca8d4b822579b12903b3c8d2e22dcc1d93aab'
    assert MORE.is_file()
    extra={(r['line'],r['split']):r for r in v.records(MORE)}
    stats={k:{m:Counter() for m in MODES} for k in ['delete','all','extended']}
    for i,(doc,t) in enumerate(zip(v.records(SRC),v.records(TRACE),strict=True)):
        assert t['line']==i and t['id']==doc['id']
        for k,z in t['scopes'].items():
            if 'error' in z:
                r=extra.pop((i,k))
                assert z['error'][:2]==r['first_error']
                group='extended'
            else:
                group=k
                r=z
            for m,x in verify(doc,r).items():
                high=x.pop('max_depth')
                j=stats[group][m]
                j.update(x)
                j['max_depth']=max(j['max_depth'],high)
        if i%500==0:print('checked',i,flush=True)
    assert not extra
    assert [s['given']['documents'] for s in stats.values()]==[1171,2564,25]
    report=dict(input=v.digest(SRC),trace=v.digest(TRACE),supplement=v.digest(MORE),
                code={p.name:v.digest(p) for p in (Path(__file__),HERE/'future_verify.py')},checks=stats)
    print(json.dumps(stats),flush=True)
    if '--write' in sys.argv:v.HERE.joinpath(REPORT).write_text(json.dumps(report,indent=1)+'\n',encoding='utf8')
    else:assert report==json.loads(REPORT.read_text(encoding='utf8'))
if __name__=='__main__':audit()
