"""Source-text estimates and independent logical audits of protected signs.
Fresh article holdouts are read only after locking both this code and parameters.
"""
import random,sys,io,zipfile,traceback,json,hashlib
from time import perf_counter_ns as clock
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import future_confirm as base
import future_interval_audit as va
import compact_linear as l
import future_compact as z
a,v,m,f,fetch,j=base.a,base.v,base.m,base.f,base.fetch,base.j
D=base.D
LOCK=D/'compact_confirm_lock.json'
TRACE=D/'compact_confirm_trace.jsonl'
RUN=D/'compact_confirm_run.json'
HISTORY=D/'compact_confirm_log.jsonl'
SEED=63485341
REPS=7
ARMS=['complete','mix8192','sparse','singles','separate']
RAW=['complete','mix8192']
MEMBERS={'D1':'OWA/depth-1/meta-dev.jsonl','D2':'OWA/depth-2/meta-dev.jsonl'}
def rawpath(member):return fetch.CACHE/member.replace('/','-')
def protocol():
    info={}
    with zipfile.ZipFile(io.BytesIO((fetch.CACHE/'directory.bin').read_bytes())) as archive:
        for k,member in MEMBERS.items():
            b=archive.getinfo('proofwriter-dataset-V2020.12.3/'+member)
            info[k]=dict(member=member,crc=hex(b.CRC),compressed=b.compress_size,bytes=b.file_size)
    assert (info['D1']['crc'],info['D2']['crc'])==('0xadab8fbc','0x4ba70c25')
    old=json.loads(base.LOCK.read_text(encoding='utf8'))['protocol']
    files=set(old['code'])|{'compact_confirm','compact_linear','future_compact','future_interval_audit','compact_summary'}
    return dict(id=1,python=sys.version,tok=a.digest(a.TOKEN),tokenizers=base.tokenizers.__version__,
      code={k:a.digest(D/(k+'.py')) for k in sorted(files)},cpu_affinity=a.P.cpu_affinity(),
      previous_lock=a.digest(base.LOCK),past_traces={p.name:a.digest(p) for p in [*base.PAST,base.TRACE]},
      pilots={p:a.digest(D/p) for p in ['future_compact_checks.json','compact_linear_pilot.json','future_compact_bench.json']},
      archive=base.prior.config(),holdouts=info,
      exposure='ProofWriter OWA depth-1 and depth-2 meta-dev public development splits locally held out as new articles. Prior work on meta-test. Earlier archive directory and README seen. Exclude exact SHA-256 of UTF-8 theory from old 7 splits, 3 traces and previous rows (D1 then D2). No claim against templates. Local timestamp, not public registration.',
      domains=['delete','all'],targets=list(j.NAMES),seed=SEED,repetitions=REPS,methods=ARMS,raw=RAW,
      semantics=old['semantics'],controls=old['controls'],
      primary='Pooled all-edit paired ratio mix8192 / complete summed per-document median solver nanoseconds, returning exactly the same five masks, on all jointly complete independently verified records. No quality loss permitted. 2000 paired document bootstrap, fixed seed 378381. Report both splits, wins, p50 ratio, 95th/99th percentiles, caps and all exclusions. Time the warm raw-to-five-position output separately. No uncertainty estimate for other machines.',
      methods_detail='complete: enumerate edit x input in packed words using byte replication and shifts, 15 residual slots and 300000 lanes max then sparse fallback. mix8192: same implementation when <=8192 cells and <=15 free, else sparse. sparse: singletons per reduced input then paired interval proofs, exact unresolved rows. singles: identical except no interval filtering. separate: existing independent exact solver (may cap, internally produces some witnesses). Caches shared. Arms shuffled each trial using deterministic per-line seeds, solver then raw timings, only warmed tokenizer. Deletes secondary. No online verification/IO in timing.',
      secondary='Report exact masks, keep counts, operating regions <=8192, >8192 but <=15 free and <=300000, common larger fallback, lane counts and steps, residual BDD, separate and singles vs mix intersections, and tail sensitivity dropping largest 5 percent by complete runtime. No post-selection into primary analysis.',
      validation='All text single flips plus every distinct compound witness tokenized and parsed. Certifying pass uses sparse regardless of timed arm, given uses separate lazy backward proof. Independent official ground truth replays cuts, exact minimum hitting lower bound including ties, interval and branching upper proof for all free submasks and all distinguishing inputs. Record errors at article or scope, no substitution. No edits count, skip timing. Log original label discrepancies.',
      caps='64 edits. Solver limits as code, 60000 BDD nodes/180000 apply/22000 cover states, 1e6 upper proof nodes. Abort on physical memory below 320 MiB every 25 rows, 740 MiB to start, process 360 MiB. Append-only resume checks every previous identity; no rerun of logged rows. No GPU or API use for inference.')
def write_row(h,d):
    h.write(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
    h.flush()
def note(**z0):
    with HISTORY.open('a',encoding='utf8',newline='\n') as out:
        write_row(out,dict(utc=datetime.now(timezone.utc).isoformat(),**z0))
def excluded():
    h=base.prior_keys()
    h.update(t['hash'] for t in v.records(base.TRACE))
    return h
def seed(ds,i,domain):
    return SEED+(1000000 if ds=='D2' else 0)+2*i+int(domain=='all')
def solver(pair,arm):
    if arm=='separate':return j.separate(*pair)
    return l.run(pair,arm)
def raw(args,arm):
    p,cs,g=m.compile_input(*args)
    out,_=solver((p,g),arm)
    return base.send(out,cs),{}
def certify(doc,split,tok,cls,ids,cs,p,g,answer):
    got,_,why=z.run((p,g),'sparse',True)
    assert got==answer
    other,_,cuts=m.x.lazy(p,g,[len(g)],trace=True,bounds=True)
    assert other[len(g)]==got['given']
    why['given']=dict.fromkeys(cuts[len(g)],())
    rev={i:list(a0) for a0,i in p.names.items()}
    rows={q:dict(keep=got[q],cuts=list(d),inputs={str(x):[rev[i] for i in u] for x,u in d.items() if u})
        for q,d in why.items()}
    item=dict(id=doc['id'],split=split,edits=[s.export() for s in cs],rows=rows)
    item['validation']=va.verify(doc,item)
    compound={x for d in why.values() for x in d if x.bit_count()>=2}
    for x in compound:m.audit_text(doc['theory'],tok,ids,cls,cs,x)
    item.update(compound=len(compound),distinct=len(g))
    return item
def describe(err):
    return [type(err).__name__,str(err)[:220],traceback.format_exc()[-580:]]
ERR=(AssertionError,KeyError,ValueError,TypeError,IndexError,RecursionError,base.r.Limit,RuntimeError)
def process(doc,ds,i,tok,rec):
    assert doc['questions']
    cls,q,edits,ids,omit=m.read_input(doc,tok)
    rec.update(tokens=len(ids),edits=len(edits),deletions=sum(x.delete for x in edits),excluded=dict(omit))
    if len(edits)>64:raise base.r.Limit('edits')
    ref=a.replay(cls,cls)
    if any(f.dual(x) in ref for x in ref):raise ValueError('initial_conflict')
    for key,t in q.items():
        assert ('Unknown',True,False,'Conflict')[(t in ref)+2*(f.dual(t) in ref)]==doc['questions'][key]['answer']
    for t in range(len(edits)):m.audit_text(doc['theory'],tok,ids,cls,edits,1<<t)
    rec['scopes']={}
    for domain in ('delete','all'):
        cs=[x for x in edits if domain=='all' or x.delete]
        if not cs:continue
        scope=rec['scopes'][domain]={}
        try:
            p=f.Program(cls,cs,q)
            g=list(dict.fromkeys(x&~1 for x in p.goals))
            rng=random.Random(seed(ds,i,domain))
            answer,tm=base.bench.timearms((p,g),rng,REPS,ARMS,solver)
            scope['solver']=tm
            msg,t2=base.bench.timearms((doc,tok,domain),rng,REPS,RAW,raw)
            scope['raw']=t2
            assert answer is not None
            if msg is not None:assert msg==base.send(answer,cs)
            scope.update(certify(doc,domain,tok,cls,ids,cs,p,g,answer))
        except ERR as e:scope['error']=describe(e)
def pilot():
    print('pilot on D5',base.guard(True),flush=True)
    tok=base.tokenizers.Tokenizer.from_file(str(a.TOKEN))
    for i,d in enumerate(a.read()):
        if i>=35:break
        item={}
        process(d,'pilot',i,tok,item)
        assert all('error' not in t for t in item['scopes'].values()),item
    print('pilot pass',base.guard())
def run():
    assert not RUN.exists() and json.loads(LOCK.read_text(encoding='utf8'))['protocol']==protocol()
    previous=0
    if TRACE.exists():
        previous=sum(1 for t in v.records(TRACE))
        if previous:
            with TRACE.open('rb') as src:src.seek(-1,2);assert src.read()==b'\n'
    note(phase='open',lock=a.digest(LOCK),lines=previous,sha256=a.digest(TRACE) if TRACE.exists() else None,
         mem=base.guard(True),cpu=a.P.cpu_affinity())
    previous_data=v.records(TRACE) if previous else iter(())
    past=excluded()
    known=set()
    loaded={}
    print('start',len(past),previous,base.guard(True),flush=True)
    for ds,member in MEMBERS.items():loaded[ds]=fetch.fetch(member)
    tm=clock()
    tok=base.tokenizers.Tokenizer.from_file(str(a.TOKEN))
    loadtime=clock()-tm
    assert tok.encode(' not',add_special_tokens=False).ids==[524]
    print('loaded',loadtime,base.guard(),flush=True)
    count=errors=0
    with TRACE.open('a',encoding='utf8',newline='\n') as sink:
        for ds,(src,info) in loaded.items():
            for i,doc in enumerate(v.records(src)):
                if not i%25:
                    z0=base.guard()
                    if not i%200:print(ds,i,count,errors,z0,flush=True)
                h=base.prior.key(doc) if doc.get('theory') else None
                row=dict(dataset=ds,line=i,id=doc['id'],hash=h,questions=len(doc.get('questions',{})))
                skip='missing' if not h else 'past' if h in past else 'duplicate' if h in known else ''
                if skip:row['skip']=skip
                else:known.add(h)
                count+=1
                if count<=previous:
                    old=next(previous_data)
                    assert all(old.get(k)==x for k,x in row.items()) and old.get('skip','')==skip
                    row=old
                else:
                    if not skip:
                        try:process(doc,ds,i,tok,row)
                        except ERR as e:row['error']=describe(e)
                    write_row(sink,row)
                if 'error' in row or any('error' in u for u in row.get('scopes',{}).values()):
                    errors+=1
                    if errors<=3:print('failure',ds,i,row.get('error'),[u.get('error') for u in row.get('scopes',{}).values()])
    assert next(previous_data,None) is None and count>=previous
    note(phase='complete',lines=count,sha256=a.digest(TRACE),errors=errors,mem=a.mem())
    a.write(RUN,dict(lock=a.digest(LOCK),input={k:s for k,(p,s) in loaded.items()},past=len(past),
        trace=a.digest(TRACE),log=a.digest(HISTORY),rows=count,unique=len(known),errors=errors,affinity=a.P.cpu_affinity(),mem=a.mem()))
    print('complete',count,errors,a.digest(TRACE))
if __name__=='__main__':
    assert __debug__
    action=sys.argv[1]
    if action=='pilot':pilot()
    elif action=='freeze':
        assert not any(p.exists() for p in [LOCK,TRACE,HISTORY,RUN])
        for member in MEMBERS.values():
            path=rawpath(member)
            assert not path.exists() and not Path(str(path)+'.raw').exists()
        a.write(LOCK,dict(frozen=datetime.now(timezone.utc).isoformat(),protocol=protocol()))
        print('frozen',a.digest(LOCK))
    elif action=='run':
        try:run()
        except MemoryError as err:
            if LOCK.exists() and not RUN.exists():note(phase='guard',error=str(err),mem=a.mem())
            raise
    else:raise ValueError('pilot / freeze / run')
