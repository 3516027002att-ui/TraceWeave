"""External checks against official OWA logic annotations, never used by inference.

Reads only the seven existing ProofWriter reference files and two official test
payloads named in confirm_lock.json. Recomputes numeric masks and audits all
logged certificates independently. No model or tokenizer is loaded.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import permutations,product
from pathlib import Path
import re,json
from time import perf_counter
import confirm_fetch as data
import confirm_main as cm
import confirm_online as co
import confirm_transfer as ct
import proofext_logic as parser
from referee_check import HERE,guard,ground,closure,answers,invert,VARS
LIT=re.compile(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)')
def load(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))
def digest(s):
    return sha256(s.encode()).hexdigest()
def h(obj):
    return digest(repr(obj))
def unpack(v):
    row=tuple((a,b,c,'-' if d=='~' else d) for a,b,c,d in LIT.findall(v['representation']))
    assert row and len(row)*8==v['representation'].count('"')
    return row
def source(d):
    cls={}
    for k in ('triples','rules'):
        for key,v in d[k].items():
            row=unpack(v)
            cls[key]=(row[:-1],row[-1])
    q=[unpack(v)[0] for v in d['questions'].values()]
    return cls,q
def normalized(cls,rename=None):
    def turn(a):
        s,p,o,v=a
        if s in VARS:s='$'
        elif rename is not None:s=rename[s]
        if p!='is' and rename is not None:o=rename[o]
        return s,p,o,v
    return tuple(sorted({(tuple(sorted({turn(t) for t in b})),turn(g)) for b,g in cls.values()}))
def canonical(cls):
    # Exact canonicalization under all permutations of constant names.
    # First group constants by an isomorphism invariant to prune permutations.
    rows=normalized(cls)
    attrs=defaultdict(list)
    for b,head in rows:
        for j,(s,p,o,v) in enumerate((*b,head)):
            tok=(len(b),int(j==len(b)),p,o if p=='is' else '',v)
            if s!='$':attrs[s].append((0,tok))
            if p!='is':attrs[o].append((1,tok))
    groups=defaultdict(list)
    for name,signature in attrs.items():groups[tuple(sorted(signature))].append(name)
    perms=[permutations(groups[k]) for k in sorted(groups)]
    return min(normalized(cls,{s:str(i) for i,s in enumerate(y for group in order for y in group)})
               for order in product(*perms))
def fingerprints(doc,cls):
    allrows=normalized(cls)
    rs=tuple(row for row in allrows if row[0])
    return dict(raw=digest(doc['theory']),normalized=h(allrows),renamed=h(canonical(cls)),ruleset=h(rs),
                rules=[h(z) for z in rs],questions=[digest(q['question']) for q in doc['questions'].values()])
class Seen:
    def __init__(self):
        self.x=defaultdict(set)
    def add(self,f):
        for k,v in f.items():
            if type(v)==list:self.x[k].update(v)
            else:self.x[k].add(v)
    def check(self,f,counts):
        for k,v in f.items():
            if type(v)==list:
                n=sum(z in self.x[k] for z in v)
                counts[k+'_seen']+=n
                counts[k+'_total']+=len(v)
                counts[k+'_at_least_one']+=bool(n)
                counts[k+'_all_seen']+=n==len(v)
            else:counts[k+'_seen']+=v in self.x[k]
def observed(t,kind,out):
    # Alignment is by the ordered official clauses, not by inference internals.
    doc,cls,q=t
    assert ' '.join(v['text'] for k in ('triples','rules') for v in doc[k].values())==doc['theory']
    fn=ct.sentence if kind=='birds-electricity' else parser.parse_sentence
    def equivalent(seq):
        def norm(a):
            if a[2]!='able-to-fly':return a
            out['modal_aliases']+=1
            return (a[0],a[1],'flying',a[3])
        xs,head=seq
        return tuple(map(norm,xs)),norm(head)
    start=0
    controls=[]
    for key,(body,h0) in cls.items():
        text=doc['rules' if body else 'triples'][key]['text']
        assert equivalent(fn(text))==(body,h0)
        # Derive enabled edits from gold polarity and lexical class.
        # Use source order only, not the tokenizer output or production mapper.
        for j,(s,p,o,v) in enumerate((*body,h0)):
            if body and j<len(body) and not text.startswith('If '):continue
            if p!='is' and v=='+':continue
            if o=='flying' and ' fly.' in text:continue
            controls.append((key,j,'-' if v=='-' else '+'))
        start+=len(text)+1
        out['annotated_clauses']+=1
    for v,a in zip(doc['questions'].values(),q,strict=True):
        assert equivalent(fn(v['question']))==((),a)
    out['annotated_questions']+=len(q)
    reach=closure(ground(cls,[]),0)
    for v,(pos,neg) in zip(doc['questions'].values(),answers(reach,q),strict=True):
        assert v['answer']==('Unknown',True,False,'Conflict')[pos+2*neg]
    return controls
def minimum(cuts):
    # Branch on an unhit short witness with many overlaps.
    # No call to deployed BDD, packed propagation, cover() or certificate code.
    forced=0
    for e in cuts:
        if e.bit_count()==1:forced|=e
    best=None
    def visit(k):
        nonlocal best
        if best is not None and (k.bit_count(),k)>=best:return
        rem=[e for e in cuts if not e&k]
        if not rem:
            best=(k.bit_count(),k)
            return
        i=min(rem,key=lambda m:(m.bit_count(),-sum(bool(m&x) for x in rem)))
        for j in range(i.bit_length()):
            if i>>j&1:visit(k|1<<j)
    visit(forced)
    return best[1]
def bounds(program,free,on):
    # Product of conservative lower / upper sets. This treats variable uses
    # independently. It may need more splits, but cannot certify an unsafe K.
    guaranteed,possible=set(),set()
    while True:
        lo,hi=set(guaranteed),set(possible)
        for seq in program:
            b=seq[:-1]
            a,t,m=seq[-1]
            if not m&free and all((p in guaranteed and q in guaranteed) if v&free
                               else ((q if v&on else p) in guaranteed) for p,q,v in b):
                lo.add(t if m&on else a)
            if all((p in possible or q in possible) if v&free
                   else ((q if v&on else p) in possible) for p,q,v in b):
                if m&free:hi.update((a,t))
                else:hi.add(t if m&on else a)
        if lo==guaranteed and hi==possible:return lo,hi
        guaranteed,possible=lo,hi
def safe(program,goals,ref,free,on,c):
    c['interval_visits']+=1
    lower,upper=bounds(program,free,on)
    if answers(lower,goals)==answers(upper,goals)==ref:return
    assert free,(goals,ref,on)
    # Partition only on the backward cone of an uncertain goal, with all other
    # controls still free for every branch and the entire goal vector rechecked.
    pending=[a[:3] for a in goals if any((t in lower)!=(t in upper) for t in (a,invert(a)))]
    seen=set()
    while pending:
        a=pending.pop()
        if a in seen:continue
        seen.add(a)
        for row in program:
            if row[-1][0][:3]!=a:continue
            for item,_,m in row:
                if m&free:
                    safe(program,goals,ref,free^m,on,c)
                    safe(program,goals,ref,free^m,on|m,c)
                    return
                pending.append(item[:3])
    raise AssertionError('No relevant variable, yet unsettled')
def inspect(cls,qs,actions,z,c,scope):
    slots=[(k,j) for k,j,v in actions if v=='-' or scope=='all']
    n=len(slots)
    assert n==z['n']
    if 'edits' in z:
        assert [v for _,v in z['edits']]==[v for _,_,v in actions if v=='-' or scope=='all']
    program=ground(cls,slots)
    targets=list({q[:3]:q for q in qs}.values())
    full=(1<<n)-1
    ref=answers(closure(program,0),targets)
    c.update(documents=1,edits=n,targets=len(targets),questions=len(qs))
    def wrong(m):
        row=answers(closure(program,m),targets)
        return next((j for j,(u,v) in enumerate(zip(ref,row,strict=True)) if u!=v),len(targets))
    tested={}
    for name,row in z['rows'].items():
        j=len(targets) if name=='all' else min(int(name),len(targets))
        cand=row['keep']
        assert 0<=cand<=full
        for e in row['cuts']:
            assert 0<e<=full and cand&e
            if e not in tested:tested[e]=wrong(e)
            assert tested[e]<j
            c.update(witnesses=1,higher_order=e.bit_count()>2)
        assert cand==minimum(row['cuts'])
        safe(program,targets[:j],ref[:j],full^cand,0,c)
        approx=row.get('pair',row.get('low'))
        if row['violation']:
            e=row['violation']
            assert e<=full and not e&approx and e.bit_count()>2
            if e not in tested:tested[e]=wrong(e)
            assert tested[e]<j
            c['unsafe_pair']+=1
        else:assert approx==cand
        c['certificates']+=1
        if name==('all' if 'all' in z['rows'] else str(len(targets))):
            c['kept']+=cand.bit_count()
    if scope=='delete' or n<=8:
        # Recompute every query prefix from the full scalar truth table.
        # For each free-set M, explicitly minimize failure prefix over all
        # completions contained in M, using a subset DP distinct from the BDD.
        upto=[wrong(i) for i in range(full+1)]
        for bit in range(n):
            m=1<<bit
            for s in range(full+1):
                if s&m:upto[s]=min(upto[s],upto[s^m])
        order=sorted(range(full+1),key=lambda k:(k.bit_count(),k))
        opt=[next(k for k in order if upto[full^k]>=j) for j in range(1,len(targets)+1)]
        for name,row in z['rows'].items():
            j=len(targets) if name=='all' else min(int(name),len(targets))
            assert row['keep']==opt[j-1]
        if 'each_kept' in z:assert z['each_kept']==opt
        c.update(exhaustive_docs=1,worlds=1<<n,world_targets=len(targets)*(1<<n),
                 exhaustive_derived_prefixes=len(targets),
                 exhaustive_compared_prefixes=len(targets) if 'each_kept' in z else len(z['rows']))
def main():
    guard()
    assert __debug__,'Do not use -O'
    assert load('confirm_lock.json')['protocol']==cm.config()
    assert load('confirm_transfer_lock.json')['protocol']==ct.config()
    assert load('confirm_online_lock.json')['protocol']==co.config()
    for stem in ('confirm','confirm_transfer','confirm_online','robust_finish'):
        info=load(stem+'_results.json')
        assert info['lock']==cm.a.digest(HERE/(stem+'_lock.json'))
        assert info['trace']==cm.a.digest(HERE/(stem+'_trace.jsonl'))
    starts=perf_counter()
    old=Seen()
    old5=Seen()
    out=dict(prior={},tests={})
    with (HERE/'robust_finish_trace.jsonl').open(encoding='utf8') as trace:
        d5={(x['id'],x['split']):x for x in map(json.loads,trace)}
    source5=Counter()
    check5={s:Counter() for s in ('delete','all')}
    for path in data.OLD:
        counts=Counter()
        with (data.CACHE/path).open(encoding='utf8') as fh:
            for i,line in enumerate(fh):
                if not i%100:guard()
                d=json.loads(line)
                cls,q=source(d)
                fp=fingerprints(d,cls)
                old.add(fp)
                counts['docs']+=1
                counts.update('QDep_'+str(v['QDep']) for v in d['questions'].values())
                if path=='OWA-depth-5-meta-test.jsonl':
                    old5.add(fp)
                    controls=observed((d,cls,q),'depth-5',source5)
                    for scope,c in check5.items():
                        key=(d['id'],scope)
                        if key in d5:inspect(cls,q,controls,d5.pop(key),c,scope)
                        else:assert scope=='delete' and all(v!='-' for _,_,v in controls)
        print(path,counts,flush=True)
        out['prior'][path]=counts
    assert not d5
    assert check5['all']['kept']==9832 and check5['delete']['kept']==590
    out['depth5_annotations']=source5
    for k,c in check5.items():out['depth5_'+k]=c
    out['prior_unique']={k:len(v) for k,v in old.x.items()}
    print('depth5',source5,check5,flush=True)
    d2=Seen()
    for kind,trace in (('depth-2','confirm_trace.jsonl'),('birds-electricity','confirm_transfer_trace.jsonl')):
        info,packed=data.load(kind)
        assert info==load('confirm_results.json')['datasets'][kind]['source']
        local=Seen()
        total,vs_prior,vs_d5,vs_local=Counter(),Counter(),Counter(),Counter()
        audits={'delete':Counter(),'all':Counter()}
        templates=Counter()
        timing=defaultdict(Counter)
        earlier=Counter()
        duplicate=[]
        names={}
        with (HERE/trace).open(encoding='utf8') as fh:
            for j,(d,r) in enumerate(zip(data.docs(packed),map(json.loads,fh),strict=True)):
                if not j%50:guard()
                assert r['hash']==digest(d['theory']) and r['id']==d['id'] and r['line']==j
                cls,q=source(d)
                fp=fingerprints(d,cls)
                old.check(fp,vs_prior)
                old5.check(fp,vs_d5)
                if kind=='depth-2':d2.add(fp)
                else:d2.check(fp,earlier)
                local.check(fp,vs_local)
                local.add(fp)
                if fp['normalized'] in names:duplicate.append([names[fp['normalized']],d['id']])
                names[fp['normalized']]=d['id']
                templates[fp['ruleset']]+=1
                reused=sum(y in old.x['rules'] for y in fp['rules'])
                group='none' if not reused else 'all' if reused==len(fp['rules']) else 'mixed'
                if kind=='birds-electricity':group=fp['ruleset'][:12]
                total['documents']+=1
                total.update('QDep_'+str(v['QDep']) for v in d['questions'].values())
                total['maxD_'+str(d['maxD'])]+=1
                controls=observed((d,cls,q),kind,total)
                for scope,check in audits.items():
                    if scope in r['scopes']:
                        z=r['scopes'][scope]
                        inspect(cls,q,controls,z,check,scope)
                        tm=timing[scope+'_'+group]
                        tm.update(documents=1,edits=z['n'],questions=z['queries'])
                        for phase in ('stream','raw','final'):
                            for arm in ('proof','pair'):tm[phase+'_'+arm]+=z['times'][phase][arm]
                    else:assert not any(v=='-' or scope=='all' for _,_,v in controls)
        out['tests'][kind]=dict(total=total,vs_prior=vs_prior,vs_depth5=vs_d5,vs_earlier_in_split=vs_local,
                                distinct_rulesets=len(templates),largest_ruleset_count=max(templates.values()),vs_d2=earlier,
                                normalized_duplicate=duplicate,posthoc_ns=timing,
                                **audits)
        for scope,c in audits.items():
            ref=(load('confirm_results.json')['datasets'][kind] if kind=='depth-2'
                 else load('confirm_transfer_results.json')['dataset'])['scope'][scope]
            for key,metric in [('documents','finished'),('edits','edits'),('kept','kept'),('targets','goals'),
                               ('witnesses','witnesses'),('certificates','stages'),('questions','questions')]:
                assert c[key]==ref[metric],(kind,scope,key,c[key],ref[metric])
        print(kind,out['tests'][kind],flush=True)
    out['sha256']={n:cm.a.digest(HERE/n) for n in ('referee_check.py','referee_source.py','confirm_lock.json',
                     'confirm_transfer_lock.json','confirm_online_lock.json','robust_finish_results.json')}
    out['seconds']=round(perf_counter()-starts,3)
    print('seconds',out['seconds'])
    (HERE/'referee_source.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
