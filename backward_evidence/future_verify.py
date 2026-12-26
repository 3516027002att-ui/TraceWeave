"""Second implementation of all-atom / arbitrary-future signed Horn retention.

Usage: python -B future_verify.py [--trace continuation_trace.jsonl]
Use --standalone to derive the reference summary before inspecting solver output.
For another split, call verify(doc, row, index=None, given=None) on each pair.
No tokenizer, production parser, graph, solver, interval, or BDD code is imported.
Official logic annotations are used only by this external verification path.
"""
from collections import Counter,defaultdict
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
import argparse,json,re,tempfile,time
import psutil

HERE=Path(__file__).resolve().parent
DATA=Path(tempfile.gettempdir())/'openo1-proofext-181233-ba19'/'OWA-depth-5-meta-test.jsonl'
INDEX=HERE/'flipworld_index.jsonl'
OLD=HERE/'robust_finish_trace.jsonl'
ATOM=re.compile(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)')
VARS={'someone','something'}
MODES=('atoms','compatible','any')
def digest(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def bitset(mask):
    return [1<<j for j in range(mask.bit_length()) if mask>>j&1]
def compile_official(doc,actions,split):
    """One source occurrence -> one bit for all its ground instances."""
    assert split in ('all','delete')
    terms={}
    entities=set()
    starts={}
    text=doc['theory']
    offs=0
    gold=[]
    for k in ('triples','rules'):
        for src,entry in doc[k].items():
            sentence=entry['text']
            starts[src]=offs
            assert text[offs:offs+len(sentence)]==sentence
            offs+=len(sentence)+1
            seq=ATOM.findall(entry['representation'])
            assert seq and 8*len(seq)==entry['representation'].count('"')
            terms[src]=seq
            for j,(s,p,o,sign) in enumerate(seq):
                if s not in VARS:entities.add(s)
                if p!='is':entities.add(o)
                role='fact' if k=='triples' else ('head' if j==len(seq)-1 else 'premise')
                if role=='premise' and not sentence.startswith('If '):continue
                if sign=='+' and (split=='delete' or p!='is'):continue
                gold.append((src,j,role,'+' if sign=='+' else '-'))
    assert offs==len(text)+1
    assert gold==[(s,j,role,op) for s,j,role,_,_,op in actions],(doc['id'],split,'controls')
    edits={}
    prev_char=prev_token=-1
    for i,(s,j,role,at,t,op) in enumerate(actions):
        assert prev_char<at and prev_token<t and at>=starts[s] and text[at]==' '
        assert (text[at:at+5]==' not ')==(op=='-')
        prev_char,prev_token=at,t
        edits[s,j]=1<<i
    ids={}
    clauses=[]
    for src,seq in terms.items():
        for e in sorted(entities) if any(t[0] in VARS for t in seq) else (None,):
            segment=[]
            mask=0
            for j,(s,p,o,sign) in enumerate(seq):
                key=(e if s in VARS else s,p,o)
                ident=ids.setdefault(key,len(ids))
                positive=1<<(2*ident)
                choose=edits.get((src,j),0)
                mask|=choose
                a,b=(positive,2*positive) if sign=='+' else (2*positive,positive)
                segment.append((a,b,choose))
            clauses.append((mask,segment))
    return clauses,sum(1<<(2*i) for i in range(len(ids))),ids
def instantiate(program,m):
    """Conjunctions encoded by OR of their literal bits, including duplicates."""
    result=[]
    for _,row in program:
        body=0
        for a,b,x in row[:-1]:body|=b if x&m else a
        a,b,x=row[-1]
        result.append((body,b if x&m else a))
    return result
def close(rules,facts=0):
    """Ordinary scalar full scans. Facts are exactly the empty-body rules."""
    state=facts
    while True:
        prior=state
        for b,h in rules:
            if b&state==b:state|=h
        if state==prior:return state
def consistent(y,positive):
    return not (y & (y>>1) & positive)
class Oracle:
    def __init__(self,doc,actions,split):
        self.program,self.positive,self.ids=compile_official(doc,actions,split)
        self.p=instantiate(self.program,0)
        self.original={0:close(self.p)}
        self.cache={0:(False,False,False)}
        self.checked=Counter()
        self.n=len(actions)
        self.valid=consistent(self.original[0],self.positive)
    def reference(self,b):
        if b not in self.original:self.original[b]=close(self.p,b)
        return self.original[b]
    def evaluate(self,m):
        """Return whether atoms / admissible futures / all futures disagree."""
        if m in self.cache:return self.cache[m]
        q=instantiate(self.program,m)
        local={0:close(q)}
        changed=local[0]!=self.original[0]
        valid=changed and self.valid
        any_change=changed
        # Common clauses are automatically entailed in both directions.
        # Test every changed grounded implication directly in the opposite theory.
        for (b,h),(u,v) in zip(self.p,q,strict=True):
            if b==u and h==v:continue
            if b not in local:local[b]=close(q,b)
            if not local[b]&h:
                any_change=True
                if consistent(self.reference(b),self.positive):valid=True
            if not self.reference(u)&v:
                any_change=True
                if consistent(self.reference(u),self.positive):valid=True
            self.checked['changed_rule_pairs']+=1
        result=changed,valid,any_change
        if self.valid:assert changed<=valid<=any_change
        else:assert not valid
        self.checked.update(variants=1,variant_closures=len(local))
        self.cache[m]=result
        return result
    def replay(self,mode,cut,inputs):
        """Verify this concrete separating context without searching for a substitute."""
        assert isinstance(inputs,list) and (mode!='atoms' or not inputs)
        seed=0
        for literal in inputs:
            assert isinstance(literal,list) and len(literal)==4
            assert all(isinstance(x,str) for x in literal)
            s,p,o,sign=literal
            assert sign in ('+','-') and (s,p,o) in self.ids,literal
            atom=1<<(2*self.ids[s,p,o]+int(sign=='-'))
            assert not atom&seed,('duplicate input',literal)
            seed|=atom
        a=self.reference(seed)
        b=close(instantiate(self.program,cut),seed)
        assert a!=b,('nonseparating input',mode,cut,inputs)
        ok_a,ok_b=consistent(a,self.positive),consistent(b,self.positive)
        assert mode!='compatible' or ok_a,('invalid reference context',mode,cut,inputs)
        return dict(replayed=1,nonempty=int(bool(seed)),input_literals=len(inputs),
                    reference_conflicts=int(not ok_a),new_conflicts=int(ok_a and not ok_b))
def minimum_hitting(witnesses):
    """Branch on one unhit witness. Used only to check the supplied lower bound."""
    if not witnesses:return 0
    fixed=0
    for z in witnesses:
        if z.bit_count()==1:fixed|=z
    best=None
    def visit(k):
        nonlocal best
        if best is not None and (k.bit_count(),k)>=best:return
        todo=[e for e in witnesses if not e&k]
        if not todo:
            best=(k.bit_count(),k)
            return
        for b in bitset(min(todo,key=int.bit_count)):visit(k|b)
    visit(fixed)
    return best[1]
def exhaustive(oracle,mode,limit):
    """Only singleton failures are forced. Enumerate every subset of all other bits."""
    d=MODES.index(mode)
    forced=0
    free=[]
    for i in range(oracle.n):
        bit=1<<i
        if oracle.evaluate(bit)[d]:forced|=bit
        else:free.append(bit)
    if len(free)>limit:raise ValueError(('explicit residual domain too large',mode,len(free)))
    masks=[sum(c) for j in range(len(free)+1) for c in combinations(free,j)]
    # The raw failure predicate need not be monotone. Visit every completion,
    # retaining its minimal failing subsets as exact lower bound constraints.
    failing=[m for m in masks if oracle.evaluate(m)[d]]
    minimal=[]
    for m in failing:
        if not any(z&m==z for z in minimal):minimal.append(m)
    shortest=[]
    for extra in masks:
        if shortest and extra.bit_count()>shortest[0].bit_count():break
        if all(extra&z for z in minimal):shortest.append(extra)
    best=forced|min(shortest)
    assert not any(not best&z for z in failing)
    mandatory=shortest[0]
    for v in shortest:mandatory&=v
    return dict(keep=best,singletons=forced.bit_count(),free=len(free),
                fixed_across_optima=forced.bit_count()+mandatory.bit_count(),
                completions=len(masks),failing=len(failing),ties=len(shortest),
                minimal_failures=forced.bit_count()+len(minimal),
                higher_order=sum(z.bit_count()>2 for z in minimal))
def verify(doc,row,*,index=None,given=None,limit=14):
    """Validate one row. 'index' is an unfiltered flipworld record, 'given' an old
    final mask or {'keep':mask}. Omitted references disable only those comparisons.
    If 'rows' is absent, return independent answers without comparing a trace.
    """
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    assert row['id']==doc['id']
    split=row['split']
    actions=row['edits']
    if index is not None:
        assert index['id']==doc['id']
        assert actions==[e for e in index['edits'] if split=='all' or e[-1]=='-']
    src=Oracle(doc,actions,split)
    out={'id':doc['id'],'split':split,'n':len(actions),'consistent':src.valid}
    rows=row.get('rows')
    if isinstance(given,dict):given=given['keep']
    if given is not None:
        if rows is not None:assert given==rows['given']['keep'],(doc['id'],split,'given')
        out['given']=given
    sizes=[]
    for j,mode in enumerate(MODES):
        ref=exhaustive(src,mode,limit)
        out[mode]=ref
        sizes.append(ref['keep'].bit_count())
        if rows is None:continue
        expected=rows[mode]
        assert ref['keep']==expected['keep'],(doc['id'],split,mode,ref,expected)
        cuts=expected['cuts']
        assert len(set(cuts))==len(cuts)
        inputs=expected.get('inputs',{})
        assert isinstance(inputs,dict) and inputs.keys()<={str(cut) for cut in cuts}
        replay=Counter()
        for cut in cuts:
            assert type(cut) is int and 0<cut<1<<src.n and cut&ref['keep']
            assert src.evaluate(cut)[j],(doc['id'],split,mode,'invalid cut',cut)
            replay.update(src.replay(mode,cut,inputs.get(str(cut),[])))
        lower=minimum_hitting(cuts)
        assert lower.bit_count()==sizes[-1],(doc['id'],split,mode,'weak lower',lower)
        ref.update(cuts=len(cuts),lex_proven=int(lower==ref['keep']),replay=replay,
                   largest_input=max(map(len,inputs.values()),default=0))
    if given is not None:assert given.bit_count()<=sizes[0]
    if src.valid:assert sizes==sorted(sizes)
    out['work']=dict(src.checked,reference_closures=len(src.original))
    return out
def records(path):
    with path.open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def guard():
    mem=psutil.virtual_memory().available
    peak=psutil.Process().memory_info().rss
    if mem<700*2**20 or peak>100*2**20:raise MemoryError((mem,peak))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--standalone',action='store_true')
    ap.add_argument('--trace',type=Path,default=HERE/'continuation_trace.jsonl')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if not __debug__:raise RuntimeError('Use normal interpreter')
    guard()
    if hasattr(psutil,'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start=time.monotonic()
    assert digest(DATA)=='c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842'
    assert digest(INDEX)==json.loads((HERE/'flipworld_audit_results.json').read_text())['index']
    assert digest(OLD)==json.loads((HERE/'robust_finish_results.json').read_text())['trace']
    baseline={(z['id'],z['split']):z['rows']['all']['keep'] for z in records(OLD)}
    offsets={}
    if not args.standalone:
        if args.trace.resolve()==(HERE/'continuation_trace.jsonl').resolve():
            assert digest(args.trace)==json.loads((HERE/'continuation_results.json').read_text(encoding='utf8'))['trace']
        with args.trace.open('rb') as f:
            while True:
                seek=f.tell()
                line=f.readline()
                if not line:break
                r=json.loads(line)
                key=r['id'],r['split']
                assert key not in offsets
                offsets[key]=seek
        fh=args.trace.open('rb')
    counts=defaultdict(Counter)
    work=defaultdict(Counter)
    stats=defaultdict(lambda:defaultdict(Counter))
    serial=[]
    try:
        for j,(doc,index) in enumerate(zip(records(DATA),records(INDEX),strict=True)):
            if j%50==0:guard()
            assert doc['id']==index['id']
            for split in ('delete','all'):
                key=doc['id'],split
                edits=[e for e in index['edits'] if split=='all' or e[-1]=='-']
                if not edits and key not in offsets:
                    counts[split]['empty_skipped']+=1
                    continue
                if args.standalone:row=dict(id=doc['id'],split=split,edits=edits)
                else:
                    fh.seek(offsets.pop(key))
                    row=json.loads(fh.readline())
                old=baseline.pop(key) if edits else 0
                z=verify(doc,row,index=index,given=old)
                counts[split].update(documents=1,edits=z['n'],inconsistent=not z['consistent'],
                                     given=old.bit_count())
                work[split].update(z['work'])
                positions=[e[-1] for e in edits]
                serial.append([*key,old,*[z[k]['keep'] for k in MODES]])
                for mode in MODES:
                    a=z[mode]
                    t=stats[split][mode]
                    k=a['keep']
                    t.update(kept=k.bit_count(),singleton=a['singletons'],completions=a['completions'],
                             failed_residual=a['failing'],minimal_failures=a['minimal_failures'],
                             higher_order=a['higher_order'],tied=(a['ties']>1),optima=a['ties'],
                             fixed_across_optima=a['fixed_across_optima'],provided_cuts=a.get('cuts',0),
                             lex_proven=a.get('lex_proven',0),
                             delete_kept=sum(op=='-' and bool(k>>i&1) for i,op in enumerate(positions)))
                    t['max_free']=max(t['max_free'],a['free'])
                    t['max_ties']=max(t['max_ties'],a['ties'])
                    if not args.standalone:
                        t.update(a['replay'])
                        t['largest_input']=max(t['largest_input'],a['largest_input'])
    finally:
        if not args.standalone:fh.close()
    assert not baseline and not offsets
    from hashlib import sha256
    res=dict(standalone=args.standalone,counts=counts,work=work,results=stats,
             mask_sha256=sha256(json.dumps(serial,separators=(',',':')).encode()).hexdigest(),
             files={p.name:digest(p) for p in [Path(__file__),DATA,INDEX,OLD]+([] if args.standalone else [args.trace])},
             seconds=round(time.monotonic()-start,3),rss_bytes=psutil.Process().memory_info().rss)
    if args.out:args.out.write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')
    print(json.dumps(res,indent=1))
if __name__=='__main__':main()
