"""Append-only recovery after the initial host memory guard.
Never retime earlier rows. Recreate the RNG by consuming the frozen schedule.
"""
from collections import Counter,defaultdict
from time import perf_counter_ns as clock,process_time
from datetime import datetime,timezone
import json,sys,random,hashlib,traceback,os
from pathlib import Path
import future_confirm as fc
import psutil
a=fc.a
HEAD='ad602d74ca8f80314890c365081b44003a8c3114f4e2966e077b4de25131c047'
LEN=7865356
HISTORY=a.BASE/'future_resume_log.jsonl'
def log(d):
    with HISTORY.open('a',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**d),separators=(',',':'))+'\n')
def main():
    assert __debug__ and not fc.OUT.exists()
    assert json.loads(fc.LOCK.read_text(encoding='utf8'))['protocol']==fc.config()
    with fc.TRACE.open('rb') as stream:assert hashlib.sha256(stream.read(LEN)).hexdigest()==HEAD
    count=sum(1 for z in fc.v.records(fc.TRACE))
    assert count>=1400
    start=clock()
    cpu=process_time()
    log(dict(event='start',script=a.digest(Path(__file__)),trace=a.digest(fc.TRACE),lines=count,
             original_abort=dict(available=209166336,rss=44675072,peak=245641216,lines=1400),memory=a.mem()))
    print('restore',count,fc.guard(True))
    prior=fc.prior_keys()
    path,info=fc.fetch.fetch(fc.MEMBER)
    assert info['sha256']=='380bad7c88f5b02ad91b06fbaa4c47a1ea6fe02d6c7841c5bc41f5623a680bab'
    fc.guard(True)
    t0=clock()
    tok=fc.tokenizers.Tokenizer.from_file(str(a.TOKEN))
    startup=clock()-t0
    assert tok.encode(' not',add_special_tokens=False).ids==[524]
    print('loaded',fc.guard(),startup)
    rng=random.Random(fc.SEED)
    hashes=set()
    totals=Counter()
    jobs=defaultdict(Counter)
    errors=[]
    seen=0
    with fc.TRACE.open('r',encoding='utf8') as src,fc.TRACE.open('a',encoding='utf8',newline='\n') as sink:
        for i,doc in enumerate(fc.v.records(path)):
            if i%50==0:
                current=fc.guard()
                if i%300==0:print(i,current,totals['ready'],len(errors),flush=True)
                sink.flush()
            totals.update(read=1,raw_questions=len(doc.get('questions',{})))
            if not doc.get('theory'):
                totals['missing']+=1
                continue
            h=fc.prior.key(doc)
            if h in prior:
                totals['old_duplicate']+=1
                continue
            if h in hashes:
                totals['duplicate']+=1
                continue
            hashes.add(h)
            totals.update(unique=1,unique_questions=len(doc.get('questions',{})))
            if seen<count:
                old=json.loads(next(src))
                assert (i,h,doc['id'])==(old['line'],old['hash'],old['id']) and 'error' not in old
                cls,qs,cs,ids,exc=fc.m.read_input(doc,tok)
                totals.update(parsed=1,tokens=len(ids),edits=len(cs),delete=sum(x.delete for x in cs),
                              ready=1,questions=len(qs),text_singletons=len(cs))
                totals.update(exc)
                for split in ('delete','all'):
                    focus=[x for x in cs if x.delete or split=='all']
                    stat=jobs[split]
                    if not focus:
                        stat['no_edits']+=1
                        assert split not in old['scopes']
                        continue
                    z=old['scopes'][split]
                    stat.update(eligible=1,questions=len(qs),edits=len(focus))
                    for field,arms in [('timing',fc.j.ARMS),('raw',fc.RAW)]:
                        order=list(arms)
                        for r in range(fc.REPS):
                            rng.shuffle(order)
                            if not r and 'error' not in z:
                                assert [k for k in order if k not in z[field]['caps']]==list(z[field]['samples'])
                    if 'error' in z:
                        assert z['error'][0] in ('Limit','ValueError') and ('explicit residual domain too large' in z['error'][1] or 'one_fact_dense_cap' in z['error'][1])
                        stat['failed']+=1
                    else:
                        assert [x.export() for x in focus]==z['edits']
                        stat.update(finished=1,extra_texts=z['extra_texts'],distinct=z['distinct'],
                                  timed_caps=len(z['timing']['caps']),raw_caps=len(z['raw']['caps']))
                seen+=1
                if seen==count:
                    log(dict(event='resumed',line=i+1,rows=seen,memory=fc.guard(),tok_load_ns=startup))
                    print('resumed from next source index',i+1,totals,jobs)
                continue
            rec=dict(id=doc['id'],hash=h,line=i)
            try:rec['scopes']=fc.process(doc,tok,rng,totals,jobs)
            except (AssertionError,KeyError,IndexError,ValueError,TypeError,RecursionError,fc.r.Limit) as e:
                rec['error']=[type(e).__name__,str(e)[:350],traceback.format_exc()[-720:]]
                errors.append([i,doc['id'],rec['error']])
            sink.write(json.dumps(rec,separators=(',',':'))+'\n')
    assert count==seen
    result=dict(lock=a.digest(fc.LOCK),input=info,trace=a.digest(fc.TRACE),prior_count=len(prior),counts=totals,
                jobs=jobs,errors=errors,tok_load_ns=startup,seconds=(clock()-start)/1e9,cpu=process_time()-cpu,
                mem=a.mem(),resumed=True,initial_trace=HEAD,bytes_before_failure=LEN,last_resume_rows=seen,
                timing_note='startup, CPU and seconds for final recovery session only; per-document medians retained, no earlier row retimed',
                recovery=a.digest(Path(__file__)))
    log(dict(event='finished',rows=totals['unique'],trace=result['trace']))
    a.write(fc.OUT,result)
    print(totals,jobs,result['seconds'],len(errors),flush=True)
if __name__=='__main__':main()
