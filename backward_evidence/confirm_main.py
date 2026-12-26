"""Previously unseen OWA tests. Freeze BEFORE opening either response body."""
import flipworld_audit as a
import flipworld_logic as f
import robust_logic as r
import robust_cert as cert
import confirm_fetch as data
import confirm_logic as x
from collections import Counter,defaultdict
from statistics import median
from time import perf_counter_ns as now,process_time,sleep
from pathlib import Path
import datetime,sys,os,random,psutil,json,gc
import tokenizers

BASE=a.BASE
LOCK=BASE/'confirm_lock.json'
OUT=BASE/'confirm_results.json'
TRACE=BASE/'confirm_trace.jsonl'
SEED=710617
REPS=3
ARMS=['proof','demand','fused','local','single','pair','fresh_pair','fresh_single','separate']
SETS=list(data.SETS)
def config():
    files=['confirm_logic','confirm_main','confirm_fetch','proofext_logic','proofext_measure',
           'proofext_fetch','flipworld_audit','flipworld_logic','probe','robust_logic',
           'robust_prune','robust_cert','robust_stream','resource_run']
    return dict(schema=1,code={k:a.digest(BASE/(k+'.py')) for k in files},tok=a.digest(a.TOKEN),
        py=sys.version,tokenizers=tokenizers.__version__,dataset=data.config(),order=SETS,seed=SEED,repeats=REPS,
        old='Development on seen OWA depth-5. Archive central directory and README only for new depth-2 and birds-electricity OWA meta-test. Exclude SHA256 of exact theory strings against all local depth-3, depth-5, NatLang splits in dataset.old and any earlier test row, in order. Do not exclude by labels or quality. No claim of eliminating structural overlap.',
        input='Use frozen parser on source and question strings only, both signs. Zero questions, parser or native coordinates failing, disagreeing labels, solver limits, unavailable data and audit failures counted explicitly. Distinct signed dual pairs by first occurrence. No-op domain records separately, no timing.',
        domain='delete only native 524 vs all same sign edits at existing native 524 or insertion boundaries. Word-level audit each singleton and every actual witness via re-tokenization and re-parsing. Higher orders symbolic. Exact minimization of cardinality then integer mask, subject to all subsets of unlocked sign changes preserving all arrived answers.',
        primary='proof = packed original + singleton + two unrestricted interval lanes, backward symbolic formulas cached per atom, remaining cyclic goals use restricted least fixed point. Minimum counterexamples and exact hitting constraints only for unresolved differences. Never enumerate all pairs. Main outcome paired sum of per-document median time for 1->4->8->all (clipped, duplicate widths skipped) vs shared pair. Count packed rows plus rule-lane attempts, indexing, symbolic operations and unresolved cyclic fallback separately. No sign of effect assumed.',
        arms=ARMS,timing='Full final query once and four prefix stream, added individually for proof/pair/fresh_pair. Arms shuffled per trial. Packed full cube shared across all prefixes for all n<=16 and first 12 at each 17..20 per dataset/domain, never larger. Separate union does not promise joint optimum. Offline validation outside online time. Report matched timing subsets, caps, unresolved and unsafe second-order results. Capture resource peaks, guard physical memory before work chunks.',
        e2e='Warm tokenizer. Raw theory and question strings to chronological retention token indices with +/- and four-state answers in first-occurrence orientation per distinct dual pair. One parse/tokenize/compile per stream with questions registered upfront; the batched arrival solver consults only current goal prefixes. One extra raw timing for rebuild from original at every arrival using pair. All parse timing excludes JSON and disk/network. Not a full-language reconstruction.',
        verification='Every 1/4/8/all prefix: verify forced and additional cuts by independent source scan, branch on minimum hitting sets and interval/split upper bound. Match full cube and other exact methods where available. Additional intermediate prefixes in the one-by-one timing compare proof vs both pair solvers. Pair-only unsafe: fresh residual BDD excluding protected bits, shortest violating witness, actual text + independent scan. Secondary union differently sized only check containment-or-independent safety. Limits logged. Gaps outside modeled signed grammar are not semantic coverage.',
        limits='64 sign edits, old ROBDD 60k nodes / 180k apply, 22k master states, 40k upper nodes, 100k lower visits; RSS 320 MiB, startup available >=1.3 GiB, CPU pinned. No model loaded. No target data prior to frozen lock.')
def guard():
    m=a.mem()
    if m['rss']>=320*2**20:raise MemoryError(m)
    if m['available']<1.3*2**30:
        print('low physical memory, pausing',m,flush=True)
        for _ in range(90):
            sleep(2)
            m=a.mem()
            if m['available']>=1.3*2**30:break
        else:raise MemoryError(m)
    return m

def read_input(doc,tok):
    cls,spans,questions=f.prepare(doc)
    text=doc['theory']
    enc=tok.encode(text,add_special_tokens=False)
    cs,excluded=f.candidates(text,cls,spans,enc)
    return cls,questions,cs,enc.ids,excluded

def compile_input(doc,tok,scope):
    cls,q,cs,ids,_=read_input(doc,tok)
    if scope=='delete':cs=[c for c in cs if c.delete]
    p=f.Program(cls,cs,q)
    return p,cs,list(dict.fromkeys(a&~1 for a in p.goals))

def packet(doc,tok,scope,method):
    p,cs,g=compile_input(doc,tok,scope)
    stages=x.widths(g)
    if method=='proof':
        ans,_,marks=x.lazy(p,g,stages,bounds=True,send=True)
    elif method=='pair':
        ans,_,marks=x.shared(p,g,stages,True,send=True)
    else:raise ValueError(method)
    # Materialize each distinct requested goal in first appearance orientation.
    original=list(dict.fromkeys(p.goals))
    ab={}
    for a in original:ab.setdefault(a&~1,a)
    all_answers=[(marks[t]&1)|((marks[t^1]&1)<<1) for t in ab.values()]
    return [(w,[(cs[i].pos,'-' if cs[i].delete else '+') for i in range(p.n) if k&(1<<i)],all_answers[:w])
            for w,k in ans.items()]

def raw_rebuild(doc,tok,scope,stages,ends):
    out=[]
    for w in stages:
        current=dict(theory=doc['theory'],questions=dict(list(doc['questions'].items())[:ends[w]]))
        p,cs,g=compile_input(current,tok,scope)
        ans,_,marks=x.shared(p,g,[w],True,send=True)
        ab={}
        for a in p.goals:ab.setdefault(a&~1,a)
        vals=[(marks[t]&1)|((marks[t^1]&1)<<1) for t in ab.values()]
        out.append((w,[(cs[i].pos,'-' if cs[i].delete else '+') for i in range(p.n) if ans[w]&(1<<i)],vals))
    return out

def timed(keys,fn,rng):
    keys=list(keys)
    samples=defaultdict(list)
    outputs={}
    failures={}
    for _ in range(REPS):
        rng.shuffle(keys)
        for arm in keys:
            if arm in failures:continue
            t=now()
            try:res=fn(arm)
            except (r.Limit,RecursionError) as why:
                failures[arm]=[str(why),now()-t]
                gc.collect()
                continue
            samples[arm].append(now()-t)
            if arm in outputs:assert res==outputs[arm]
            outputs[arm]=res
    return {arm:[median(samples[arm]),res] for arm,res in outputs.items()},failures

def pair_violation(p,goals,k):
    # Independent of online methods. Existence is checked by exact decision diagram.
    import robust_prune as prune
    todo,_=prune.uncertain(p,goals,k)
    if not todo:return None
    back=x.incoming(p)
    q,_=x.slice_program(p,back,todo,k)
    b=r.BDD(p.n)
    for bit in r.lowbits(k):b.flips[bit.bit_length()-1]=0
    b,root,*_=r.diagram(q,todo,b)
    v=b.counterexample(root,k)
    if v==b.bad:return None
    assert v.bit_count()>=3 and not v&k
    return v

def audit_text(text,tok,ids,cls,cs,bits):
    w=[x.bit_length()-1 for x in r.lowbits(bits)]
    revised,expected=f.edit(text,ids,cs,w)
    assert tok.encode(revised,add_special_tokens=False).ids==expected
    altered,_=f.parse_theory(revised)
    assert altered==f.revised(cls,cs,w)
    return altered

def instance(doc,tok,scope,cls,questions,cs,ids,eligible,rng):
    p=f.Program(cls,cs,questions)
    ends={}
    seen={}
    for j,v in enumerate(p.goals,1):
        if (v&~1) not in seen:
            seen[v&~1]=v
            ends[len(seen)]=j
    g=list(seen)
    stages=x.widths(g)
    rev={v:k for k,v in p.names.items()}
    result=dict(n=p.n,goals=len(g),edits=[[c.pos,'-' if c.delete else '+'] for c in cs],
               facts=len(p.facts),rules=len(p.rules),queries=len(questions),stages=list(stages),
               times={},work={},caps={},audit={},rows={})
    schedules={'stream':stages,'final':[len(g)],'each':list(range(1,len(g)+1))}
    outputs={}
    for sched,lens in schedules.items():
        methods=['proof','pair','fresh_pair'] if sched=='each' else ARMS+(['cube'] if eligible else [])
        z,failed=timed(methods,lambda k:x.run(p,g,lens,k),rng)
        outputs[sched]=z
        result['times'][sched]={k:dt for k,(dt,_) in z.items()}
        result['work'][sched]={k:w for k,(_,(ans,w)) in z.items()}
        result['caps'][sched]=failed
    raw,failed=timed(['proof','pair','rebuild'],lambda k:raw_rebuild(doc,tok,scope,stages,ends) if k=='rebuild'
                   else packet(doc,tok,scope,k),rng)
    result['times']['raw']={k:dt for k,(dt,_) in raw.items()}
    result['caps']['raw']=failed
    t=now()
    app=Counter()
    baseline=a.replay(cls,cls)
    orig=[int(rev[i] in baseline)+2*int(rev[i^1] in baseline) for i in seen.values()]
    mats,_,cuts=x.lazy(p,g,stages,trace=True,bounds=True)
    audit_set=set()
    for i in stages:
        k=mats[i]
        targets=[rev[y] for y in g[:i]]
        proof=cuts[i]
        old=cert.offline_replay(cls,cs,targets,k,proof)
        lv=cert.min_cardinality(proof,k.bit_count())
        uv,us=cert.independent_upper(p,g[:i],k,old)
        app.update(stages=1,witnesses=len(proof),high=sum(z.bit_count()>=3 for z in proof),
                   lower_visits=lv,upper_visits=uv,upper_steps=us,upper_split=int(uv>1))
        audit_set.update(proof)
        approx,_=r.approx(p,g[:i])
        assert approx.bit_count()<=k.bit_count()
        violation=pair_violation(p,g[:i],approx)
        if violation:
            audit_set.add(violation)
            cert.offline_replay(cls,cs,targets,k,[violation])
            app['unsafe_pair']+=1
        else:assert approx==k
        result['rows'][i]=dict(keep=k,cuts=proof,pair=approx,violation=violation,lower=lv,upper=uv)
        for sched,z in outputs.items():
            for arm,(_,(ans,w)) in z.items():
                if i not in ans:continue
                if arm=='separate':
                    assert ans[i].bit_count()>=k.bit_count()
                    if k&~ans[i]:cert.independent_upper(p,g[:i],ans[i],old)
                    result['rows'][i]['separate']=ans[i]
                else:assert ans[i]==k,(sched,arm,ans[i],k,i)
    for bits in audit_set:
        audit_text(doc['theory'],tok,ids,cls,cs,bits)
        app['text_witnesses']+=1
    z=outputs['each']
    if 'proof' in z:
        for arm,(_,(ans,_)) in z.items():assert ans==z['proof'][1][0],arm
    result['each_kept']=[k for k in z['proof'][1][0].values()] if 'proof' in z else []
    expected=[(i,[result['edits'][j] for j in range(p.n) if k&(1<<j)],orig[:i]) for i,k in mats.items()]
    expected=[(i,[tuple(z) for z in edits],answers) for i,edits,answers in expected]
    for arm,(_,pkt) in raw.items():assert pkt==expected,(arm,pkt,expected)
    app['ns']=now()-t
    result['audit']=app
    return result

def run_set(kind,tok,prior,trace,rng):
    counts=Counter()
    by_scope=defaultdict(Counter)
    failures=[]
    errors=Counter()
    info,payload=data.load(kind)
    print('verified',info)
    local=set()
    prior_count=len(prior)
    sizes=defaultdict(Counter)
    begin=now()
    def fail(step,why):
        errors[step]+=1
        if len(failures)<25:failures.append([j,doc.get('id'),step,type(why).__name__,str(why)[:180]])
    for j,doc in enumerate(data.docs(payload)):
        if j%25==0:
            m=guard()
            if j%200==0:print(kind,j,counts['ready'],errors,m,flush=True)
        counts.update(docs=1,raw_questions=len(doc.get('questions',{})))
        if 'theory' not in doc:
            fail('missing_theory',ValueError())
            continue
        key=data.key(doc)
        if key in prior:
            counts['old_overlap']+=1
            continue
        if key in local:
            counts['duplicate']+=1
            continue
        local.add(key)
        if not doc.get('questions'):
            fail('no_questions',ValueError())
            continue
        counts.update(unique=1,unique_questions=len(doc['questions']))
        try:cls,questions,cs,ids,exc=read_input(doc,tok)
        except (AssertionError,KeyError,ValueError,TypeError,IndexError) as e:
            fail('parse_or_map',e)
            continue
        counts.update(parsed=1,parsed_questions=len(questions),tokens=len(ids))
        counts.update(exc)
        if len(cs)>64:
            fail('n_cap',r.Limit(len(cs)))
            continue
        counts.update(all_edits=len(cs),deletions=sum(c.delete for c in cs))
        try:
            baseline=a.replay(cls,cls)
            for name,atom in questions.items():
                y=(atom in baseline)+2*(f.dual(atom) in baseline)
                ref=('Unknown',True,False,'Conflict')[y]
                if ref!=doc['questions'][name]['answer']:raise AssertionError([name,ref])
            for i in range(len(cs)):audit_text(doc['theory'],tok,ids,cls,cs,1<<i)
        except (AssertionError,KeyError,ValueError,TypeError,IndexError) as e:
            fail('labels_or_singletons',e)
            continue
        counts.update(ready=1,ready_questions=len(questions),audited_singletons=len(cs))
        rec=dict(dataset=kind,id=doc['id'],line=j,hash=key,scopes={})
        for scope in ('delete','all'):
            focus=[c for c in cs if scope=='all' or c.delete]
            n=len(focus)
            totals=by_scope[scope]
            if not n:
                totals['no_edits']+=1
                continue
            sizes[scope][n]+=1
            eligible=n<=16 or (n<=20 and sizes[scope][n]<=12)
            totals.update(eligible=1,edits=n,questions=len(questions),cube_eligible=int(eligible))
            try:
                z=instance(doc,tok,scope,cls,questions,focus,ids,eligible,rng)
            except (AssertionError,r.Limit,KeyError,ValueError,TypeError,IndexError,RecursionError) as e:
                import traceback
                fail(scope+'_solver_or_audit',e)
                if errors[scope+'_solver_or_audit']<=2:traceback.print_exc()
                continue
            rec['scopes'][scope]=z
            totals.update(finished=1,goals=z['goals'],kept=z['rows'][z['goals']]['keep'].bit_count(),
                final_unsafe=int(bool(z['rows'][z['goals']]['violation'])),
                capped=sum(len(k) for k in z['caps'].values()))
            totals.update(z['audit'])
        trace.write(json.dumps(rec,separators=(',',':'))+'\n')
    prior.update(local)
    return dict(source=info,prior_count=prior_count,counts=counts,scope=by_scope,errors=errors,
                failures=failures,sizes=sizes,elapsed_s=(now()-begin)/1e9)

def main():
    lock=json.loads(LOCK.read_text(encoding='utf8'))
    assert lock['protocol']==config()
    guard()
    start=now()
    cpu=process_time()
    prior=data.excluded()
    print('pre-exposure exclusions',len(prior),guard())
    t=now()
    tok=tokenizers.Tokenizer.from_file(str(a.TOKEN))
    dt=now()-t
    assert tok.encode(' not',add_special_tokens=False).ids==[524]
    print('tokenizer loaded',guard())
    rng=random.Random(SEED)
    output=dict(lock=a.digest(LOCK),tokenizer_load_ns=dt,after_tokenizer=a.mem(),datasets={})
    with TRACE.open('w',encoding='utf8',newline='\n') as trace:
        for kind in SETS:
            try:result=run_set(kind,tok,prior,trace,rng)
            except OSError as ex:
                result=dict(unavailable=str(ex))
            output['datasets'][kind]=result
            trace.flush()
            a.write(OUT,output)
            print(kind,result.get('counts'),result.get('errors'),result.get('scope'),flush=True)
    output.update(trace=a.digest(TRACE),elapsed_s=(now()-start)/1e9,cpu_s=process_time()-cpu,end=a.mem())
    a.write(OUT,output)
    print('finished',output['elapsed_s'],output['end'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        assert not LOCK.exists()
        a.write(LOCK,dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol=config()))
        print(a.digest(LOCK))
    elif sys.argv[1]=='run':main()
    else:raise ValueError()
