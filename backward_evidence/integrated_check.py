"""Oracle side only. Per-source metadata, exact minimal supports, independent
transversal scan, raw ID alignment and proof edge replay. No solver tuning.
"""
from collections import Counter,defaultdict
from itertools import combinations
import random
import json,hashlib
from proofext_audit import solve as official,atoms,hit
from proofext_logic import parse_theory,parse_sentence,dual
from integrated_logic import LEVELS, METHODS, batch, project, fast, detect,hist,spans,Native
from proofext_fetch import CACHE

def independent_intervals(proofs,limit):
    # Rebuild cuts from formal minimal supports at every prefix that can change.
    old={}
    out={}
    first=0
    for t in sorted({p.bit_length() for p in proofs if p.bit_length()<=limit}):
        if first==0:first=t
        minimal=hit({p for p in proofs if p.bit_length()<=t})
        current={v for v in minimal if v.bit_count()<=2}
        for v in set(old)-current:
            out[v]=(old.pop(v),t)
        for v in current-set(old):
            assert v not in out
            old[v]=t
    if not first:return ()
    for v,start in old.items():out[v]=(start,limit+1)
    single=[]
    pair=[]
    for m,(a,b) in out.items():
        j=m.bit_length()
        if m.bit_count()==1:
            assert a==first
            single.append((j,b))
        else:
            v=m^(1<<(j-1))
            pair.append((v.bit_length(),j,a,b))
    return first,tuple(sorted(single)),tuple(sorted(pair))

def replay(z,target,t,meta):
    start,dag=z
    assert start<=t
    rows={a:(s,body) for a,s,body in dag}
    checked=set()
    def visit(a,path):
        assert a not in path
        if a in checked:return
        k,body=rows[a]
        assert k<=start
        raw=meta[k-1]
        # Each occurrence of the shared variable must agree on its binding.
        assert len(body)+1==len(raw)
        allowed=False
        for b in ([body] if len(body)<2 else [body,tuple(reversed(body))]):
            mapping=set()
            for pat,obs in zip(raw,(*b,a)):
                if pat[1:]!=obs[1:]:break
                if pat[0] in ('someone','something'):mapping.add(obs[0])
                elif pat[0]!=obs[0]:break
            else:
                if len(mapping)<=1:allowed=True
        assert allowed,(raw,body,a,k)
        for parent in body:visit(parent,path|{a})
        checked.add(a)
    visit(target,set())
    assert checked==set(rows)
    assert max(k for k,b in rows.values())==start
    return {k for k,b in rows.values()}

def gold_native(tk,text,ss):
    enc=tk.encode(text,add_special_tokens=False)
    groups=defaultdict(list)
    k=1
    for i,(a,b) in zip(enc.ids,enc.offsets):
        while a>=ss[k-1][1]:k+=1
        assert a>=ss[k-1][0] and b<=ss[k-1][1]
        groups[k].append((i,a,b))
    return {k:tuple(z) for k,z in groups.items()}

def audit(d,tk,rng,c,memo):
    text=d['theory']
    ss=spans(text)
    n=len(ss)
    cls,_=parse_theory(text)
    ids={k:1<<i for i,k in enumerate(cls)}
    raw={**d['triples'],**d['rules']}
    reps=[atoms(raw[k]['representation']) for k in cls]
    for i,(key,(body,head)) in enumerate(cls.items()):
        assert list(body)+[head]==reps[i],(body,head,reps[i])
        assert text[slice(*ss[i])].strip()==raw[key]['text']
        assert text[slice(*ss[i])][:-1].rsplit(' ',1)[-1]==head[2].split()[-1]
    c.update(theories=1,source_rows=n,source_chars=len(text))
    ref=official(d,ids)
    target={x:n for x,z in ref.items() if z}
    rows=project(text,ss,None,False)
    full=detect(rows,target)
    eta,parents=fast(rows,True)
    assert set(target)==set(eta)==set(full)
    gold=gold_native(tk,text,ss)
    for mode in ('shared','words','cached'):
        assert gold==Native(tk,None,memo[mode]).run(text,ss,set(gold),mode)
    c.update(source_ids=sum(map(len,gold.values())))
    for a in target:
        true=independent_intervals(ref[a],n)
        assert true==hist(full[a],n) and eta[a]==true[0],(d['id'],a)
        c.update(all_atoms=1,all_single=len(true[1]),all_double=len(true[2]))
    questions=[]
    for q in d['questions'].values():
        a=atoms(q['representation'])[0]
        assert a==parse_sentence(q['question'])[1]
        pair=bool(ref[a]),bool(ref[dual(a)])
        assert pair==(q['answer'] is True,q['answer'] is False)
        c.update(questions=1,known=int(any(pair)))
        questions.append(q['question'])
    # Every final question plus one extra random prefix for that question.
    query=[(n,q) for q in questions]+[(rng.randint(1,n),q) for q in questions]
    rng.shuffle(query)
    observed={}
    for level in LEVELS:
        expected,data=batch(text,query,level,'shared',tk,detail=True)
        for method in (('private','versions','cone') if level=='answer' else METHODS):
            if method=='shared':continue
            assert expected==batch(text,query,level,method,tk,word_cache=memo[method]),(level,d['id'],method)
            c['byte_comparisons']+=len(query)
        for (t,q),(pair,native) in zip(query,data):
            root=parse_sentence(q)[1]
            sent=set()
            for a,result in zip((root,dual(root)),pair):
                if (a,t) not in observed:observed[a,t]=independent_intervals(ref[a],t)
                true=observed[a,t]
                assert bool(result)==bool(true)
                if level=='history':
                    assert result==true
                    if result:
                        sent.update(j for j,u in result[1])
                        for j,k,u,v in result[2]:sent.update((j,k))
                if level=='proof' and true:
                    assert result[0]==true[0]
                    sent.update(replay(result,a,t,reps))
                    c.update(replayed=1,nodes=len(result[1]))
            assert set(native)==sent
            assert all(k<=t and native[k]==gold[k] for k in native)
            c.update(checked_slots=2,record_groups=len(native),checked_ids=sum(map(len,native.values())))
    c['distinct_asked_slots']+=len(observed)

def fingerprints(d):
    h=lambda s:hashlib.sha256(s.encode('utf-8')).hexdigest()
    return (h(d['theory']),h('\n'.join(sorted(d['theory'][:-1].split('. ')))),
            h('\n'.join(sorted(z['representation'] for z in [*d['triples'].values(),*d['rules'].values()]))))
def overlap(now,stage):
    out={}
    for name in ['OWA-depth-5-meta-dev.jsonl','OWA-depth-5-meta-test.jsonl']+(['OWA-depth-3-meta-dev.jsonl'] if stage=='test' else []):
        if not (CACHE/name).is_file():
            from proofext_fetch import fetch
            fetch('OWA/depth-'+name[10]+'/meta-'+name.split('-')[-1])
        with (CACHE/name).open(encoding='utf8') as f:
            old=list(zip(*(fingerprints(json.loads(l)) for l in f)))
        out[name]={label:sum(x in set_old for x in cur)
                   for label,cur,prev in zip(('text','unordered_sentences','unordered_formal'),zip(*now),old)
                   for set_old in [set(prev)]}
    return out

def challenge(tk):
    # Older rule, later premise. Redundancy, self-support, duplicate premises,
    # both signs, and a last-word collision with a different predicate.
    texts=[
     'If Anne is red then Anne is blue. Anne is red. Anne is not blue. Anne is blue.',
     'If someone is red then they are green. If someone is green then they are red. Anne is red. Anne is green.',
     'If someone is red and red then they are blue. Anne is red. Anne is red. Anne is red. Anne is blue.',
     'If something likes the mouse then the mouse sees the bear. The bear likes the mouse. The mouse visits the bear. The mouse sees the bear.',
     'If Anne is green and someone is blue then they are red. Erin is blue. Anne is green. Erin is not red.'
    ]
    from temporal_eval import brute
    from temporal_logic import graph,intervals
    count=Counter()
    for text in texts:
        cls,_=parse_theory(text)
        g=graph(cls)
        ref=brute(g)
        rows=project(text,spans(text),None,False)
        request=[(t,a) for t in range(1,g.n+1) for a in g.atoms]
        for t,a in request:
            for whatever in (True,False):
                z=project(text,spans(text),[(t,a)],whatever)
                out=detect(z,{a:t})
                assert hist(out.get(a,()),t)==hist(ref[g.lookup[a]],t)
                assert (a in fast([r for r in z if r[0]<=t],True)[0])==bool(hist(ref[g.lookup[a]],t))
                count['slot_checks']+=1
        count.update(cases=1)
    return count
