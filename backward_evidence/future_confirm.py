"""Before any D1 target text: pilot (D5), freeze, then run the exact lock.
No production logic is allowed to inspect annotations or labels.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from time import perf_counter_ns as clock,process_time
from pathlib import Path
import json,sys,random,io,zipfile,traceback
import confirm_fetch as prior
import confirm_main as m
import continuation_bench as bench
import continuation_logic as c
import continuation_one as o
import continuation_one_run as oner
import future_joint as j
import future_verify as v
import proofext_fetch as fetch
import robust_cert as cert
import robust_logic as r
import tokenizers
a=m.a
f=m.f
D=a.BASE
LOCK=D/'future_confirm_lock.json'
TRACE=D/'future_confirm_trace.jsonl'
OUT=D/'future_confirm_results.json'
MEMBER='OWA/depth-1/meta-test.jsonl'
PAST=[D/k for k in ('confirm_trace.jsonl','confirm_transfer_trace.jsonl')]
REPS=5
RAW=['union','reduced','cone']
SEED=2166607
def config():
    with zipfile.ZipFile(io.BytesIO((fetch.CACHE/'directory.bin').read_bytes())) as archive:
        meta=archive.getinfo('proofwriter-dataset-V2020.12.3/'+MEMBER)
        assert meta.CRC==0x357ff0e5 and meta.compress_size==1618533
    code=['future_confirm','future_joint','continuation_bench','continuation_fast','continuation_logic',
          'continuation_one','continuation_one_run','future_verify','continuation_main','confirm_fetch','confirm_main',
          'confirm_logic','proofext_logic','proofext_fetch','proofext_measure','probe','flipworld_logic','flipworld_audit',
          'robust_cert','robust_prune','robust_logic','robust_stream','resource_run','future_summary']
    return dict(code={k:a.digest(D/(k+'.py')) for k in code},python=sys.version,tokenizers=tokenizers.__version__,
        tok=a.digest(a.TOKEN),archive=prior.config(),past={p.name:a.digest(p) for p in PAST},
        member=MEMBER,crc=hex(meta.CRC),bytes=meta.file_size,compressed=meta.compress_size,
        targets=list(j.NAMES),solvers=j.ARMS,raw=RAW,reps=REPS,seed=SEED,
        exposure='Previously opened D5 exploration and D2/birds trials. For D1 meta-test the central directory only before freeze. Exclude exact UTF8 theory SHA256 overlap with the listed 7 old splits and both past traces, then repeats within D1. No guarantee against template overlap.',
        semantics='Same fixed entities. Explicit signs are separate atoms. Arbitrary subset of unprotected edits may flip. Unit costs, equal cardinality ties use lowest source-order integer. Contracts: given target duals, present whole closure, at most one compatible ground signed fact, all consistent extensions for P, all facts incl. conflict. A changed closure or new conflict counts against P. Report initial conflicts separately.',
        controls='Use source and question text only, native tokenizer 524 deletion, then full sign domain (incl. insertion boundaries). Primary description: all five total kept counts, increase/turnover from current all atoms to one and compatible, on delete then expanded; report no-edit, missing labels, parse errors, caps, discrepancies separately. No assertion of full token compression.',
        primary='Paired total solver median ns reduced/union in expanded domain, for delivering all five exact masks. union merges candidate bodies of either polarity and body-used singleton supplements. reduced removes initial consequences, suppresses obviously conflicting singles for one, enumerates only premise switches. No assumption of speed advantage. Bootstrap 2000 document-paired totals. Secondary cone adds backward single-supplement pruning. separate uses 3 packed future contracts plus given and one independently. Separate also returns one-fact witness internally.',
        secondary='Count actual packed lanes, rule dequeues, per-document ns quantiles and paired comparisons. Raw text to all five signed operator/position lists, parser + tokenization + program grounding + proof + packet materialization, no disk, transport, audit, model or tokenizer startup. One warm tokenizer. All arms per doc random order, 5 repeats, CPU affinity one. Confirm descriptive counts and comparison only where independently checked. No transfer to new languages.',
        verify='Check original labels and reparse every text singleton plus every observed separating mask. Given: backward ROBDD, source sentence replay and independent ternary bounds plus lower hit. Atoms/compatible/any: symbolic reference, scalar official grounder, independent entailment/complete residual re-evaluation, every supplied witness. One: independent scalar replay of all ground singletons for each relevant version and exact hitting. Mismatches preserved as errors. No-edits counted separately.',
        caps='64 edits. bit or joint up to 15 remaining, 300k packed lanes. single one up to 13 after all mandatory, 300k joint lanes. official oracle <=14 remaining (one <=13). BDD 60k nodes 180k apply, cover 22k memo. process RSS 360 MiB and start available >=740 MiB, chunk minimum available 320 MiB. Catch per-arm caps and per-scope audit exceptions, do not silently replace methods. Fatal host error preserves partial trace.')
def guard(start=False):
    z=a.mem()
    if z['available']<(740 if start else 320)*2**20 or z['rss']>360*2**20:raise MemoryError(z)
    return z
def prior_keys():
    hashes=prior.excluded()
    for p in PAST:
        for row in v.records(p):hashes.add(row['hash'])
    return hashes
def packet(args,arm):
    doc,tok,split=args
    p,cs,g=m.compile_input(doc,tok,split)
    ans,_=j.run((p,g),arm)
    return {k:[(cs[i].pos,'-' if cs[i].delete else '+') for i in range(p.n) if mask>>i&1] for k,mask in ans.items()},{}
def send(ans,cs):
    return {k:[(cs[i].pos,'-' if cs[i].delete else '+') for i in range(len(cs)) if mask>>i&1] for k,mask in ans.items()}
def run_scope(doc,split,tok,cls,qs,cs,ids,rng):
    p=f.Program(cls,cs,qs)
    g=list(dict.fromkeys(a&~1 for a in p.goals))
    assert g and p.n
    ref,tm=bench.timearms((p,g),rng,REPS,j.ARMS,j.run)
    msg,raw=bench.timearms((doc,tok,split),rng,REPS,RAW,packet)
    rev={i:x for x,i in p.names.items()}
    got,meta=c.solve(p)
    rows={}
    for mode,(keep,why) in got.items():
        rows[mode]=dict(keep=keep,cuts=list(why),
           inputs={str(mask):[list(rev[i]) for i in vals] for mask,vals in why.items() if vals})
    rows['one'],work,elapsed=oner.record(p)
    given,_,cuts=m.x.lazy(p,g,[len(g)],trace=True,bounds=True)
    k=given[len(g)]
    proof=cuts[len(g)]
    rows['given']=dict(keep=k,cuts=proof)
    optimum={q:rows[q]['keep'] for q in j.NAMES}
    if ref is not None:assert optimum==ref,('fast/slow mismatch',optimum,ref)
    if msg is not None:assert msg==send(optimum,cs),('raw mismatch',)
    assert list(map(int.bit_count,optimum.values()))==sorted(mask.bit_count() for mask in optimum.values())
    cert_base=cert.offline_replay(cls,cs,[rev[i] for i in g],k,proof)
    lower=cert.min_cardinality(proof,k.bit_count())
    upper,us=cert.independent_upper(p,g,k,cert_base)
    assert v.minimum_hitting(proof)==k
    rec=dict(id=doc['id'],split=split,edits=[z.export() for z in cs],rows=rows)
    audit=v.verify(doc,rec,limit=14)
    audit['one']=o.verify_one(doc,rec)
    audit['given']=dict(lower=lower,upper=upper,steps=us)
    combos=set(x for row in rows.values() for x in row['cuts'] if x.bit_count()>=2)
    for mask in combos:m.audit_text(doc['theory'],tok,ids,cls,cs,mask)
    rec.update(distinct=len(g),timing=tm,raw=raw,checker=audit,extra_texts=len(combos),
               symbolic_work=meta,one_work=work,one_ns=elapsed)
    return rec
def process(doc,tok,rng,tot,jobs):
    key=doc['id']
    if not doc.get('questions'):raise ValueError('no_questions')
    cls,qs,cs,ids,exc=m.read_input(doc,tok)
    if len(cs)>64:raise r.Limit('position_cap')
    tot.update(parsed=1,tokens=len(ids),edits=len(cs),delete=sum(x.delete for x in cs))
    tot.update(exc)
    baseline=a.replay(cls,cls)
    if any(f.dual(x) in baseline for x in baseline):
        tot['initial_conflict']+=1
        return {}
    for name,t in qs.items():
        ref=('Unknown',True,False,'Conflict')[(t in baseline)+2*(f.dual(t) in baseline)]
        assert ref==doc['questions'][name]['answer'],('original_label',name)
    for jx in range(len(cs)):m.audit_text(doc['theory'],tok,ids,cls,cs,1<<jx)
    tot.update(ready=1,questions=len(qs),text_singletons=len(cs))
    results={}
    for split in ('delete','all'):
        focus=[x for x in cs if x.delete or split=='all']
        stat=jobs[split]
        if not focus:
            stat['no_edits']+=1
            continue
        stat.update(eligible=1,questions=len(qs),edits=len(focus))
        try:
            res=run_scope(doc,split,tok,cls,qs,focus,ids,rng)
            results[split]=res
            stat.update(finished=1,extra_texts=res['extra_texts'],distinct=res['distinct'],
                       timed_caps=len(res['timing']['caps']),raw_caps=len(res['raw']['caps']))
        except (AssertionError,KeyError,IndexError,ValueError,TypeError,RecursionError,r.Limit) as e:
            stat['failed']+=1
            results[split]=dict(error=[type(e).__name__,str(e)[:350],traceback.format_exc()[-720:]])
            if stat['failed']<=2:print('scope failure',key,split,results[split])
    return results
def pilot():
    totals=Counter()
    jobs=defaultdict(Counter)
    rng=random.Random(SEED)
    tok=tokenizers.Tokenizer.from_file(str(a.TOKEN))
    for jx,doc in enumerate(a.read()):
        if jx>=24:break
        result=process(doc,tok,rng,totals,jobs)
        assert all('error' not in z for z in result.values())
    print('seen D5 pilot',totals,jobs,guard())
def main():
    assert __debug__ and json.loads(LOCK.read_text(encoding='utf8'))['protocol']==config()
    assert not OUT.exists() and not TRACE.exists()
    t=clock()
    cpu=process_time()
    print('lock',a.digest(LOCK),guard(True))
    prior_hashes=prior_keys()
    print('prior',len(prior_hashes),guard(True))
    path,info=fetch.fetch(MEMBER)
    assert info['crc32']=='0x357ff0e5' and info['compressed_size']==1618533
    t0=clock()
    tok=tokenizers.Tokenizer.from_file(str(a.TOKEN))
    startup=clock()-t0
    assert tok.encode(' not',add_special_tokens=False).ids==[524]
    print('loaded',guard(),info)
    rng=random.Random(SEED)
    hashes=set()
    totals=Counter()
    jobs=defaultdict(Counter)
    errors=[]
    with TRACE.open('x',encoding='utf8',newline='\n') as sink:
        for i,doc in enumerate(v.records(path)):
            if i%50==0:
                current=guard()
                if i%300==0:print(i,current,totals['ready'],len(errors),flush=True)
            totals.update(read=1,raw_questions=len(doc.get('questions',{})))
            if not doc.get('theory'):
                totals['missing']+=1
                continue
            h=prior.key(doc)
            if h in prior_hashes:
                totals['old_duplicate']+=1
                continue
            if h in hashes:
                totals['duplicate']+=1
                continue
            hashes.add(h)
            totals.update(unique=1,unique_questions=len(doc.get('questions',{})))
            rec=dict(id=doc['id'],hash=h,line=i)
            try:rec['scopes']=process(doc,tok,rng,totals,jobs)
            except (AssertionError,KeyError,IndexError,ValueError,TypeError,RecursionError,r.Limit) as e:
                rec['error']=[type(e).__name__,str(e)[:350],traceback.format_exc()[-720:]]
                errors.append([i,doc['id'],rec['error']])
                if len(errors)<=2:print('parse or validation error',errors[-1])
            sink.write(json.dumps(rec,separators=(',',':'))+'\n')
    result=dict(lock=a.digest(LOCK),input=info,trace=a.digest(TRACE),prior_count=len(prior_hashes),counts=totals,
                jobs=jobs,errors=errors,tok_load_ns=startup,seconds=(clock()-t)/1e9,cpu=process_time()-cpu,mem=guard())
    a.write(OUT,result)
    print('finished',totals,jobs,result['seconds'],len(errors),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Never disable assertions')
    if sys.argv[1]=='pilot':pilot()
    elif sys.argv[1]=='freeze':
        assert not LOCK.exists() and not TRACE.exists() and not OUT.exists()
        assert not (fetch.CACHE/MEMBER.replace('/','-')).exists()
        assert not (fetch.CACHE/(MEMBER.replace('/','-')+'.raw')).exists()
        a.write(LOCK,dict(frozen=datetime.now(timezone.utc).isoformat(),protocol=config()))
        print('frozen',a.digest(LOCK))
    elif sys.argv[1]=='run':main()
    else:raise ValueError('pilot, freeze or run')
