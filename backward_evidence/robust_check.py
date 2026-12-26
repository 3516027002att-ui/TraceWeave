"""Offline certificate verifier. No ROBDD, online optimum or previous answers requested."""
from collections import Counter
from itertools import product
import json,sys,argparse
from time import perf_counter
import robust_cases as c
import robust_cert as cert
import robust_main as m
import robust_finish as done
import robust_stream_run as streaming
import flipworld_logic as f
import flipworld_audit as a

def load():
    m.verify()
    assert json.loads(done.LOCK.read_text(encoding='utf8'))==done.config()
    assert json.loads(streaming.LOCK.read_text(encoding='utf8'))==streaming.config()
    main=json.loads(m.OUT.read_text(encoding='utf8'))
    extension=json.loads(done.OUT.read_text(encoding='utf8'))
    streamed=json.loads(streaming.OUT.read_text(encoding='utf8'))
    assert main['lock']==a.digest(m.LOCK) and main['trace']==a.digest(m.TRACE)
    assert extension['lock']==a.digest(done.LOCK) and extension['trace']==a.digest(done.TRACE)
    assert extension['stress']==a.digest(done.STRESS)
    assert streamed['lock']==a.digest(streaming.LOCK)
    for name in ('robust_resource.json','robust_finish_resource.json','robust_stream_resource.json'):
        assert json.loads((a.BASE/name).read_text(encoding='utf8'))['exit']==0
    return extension

def verify(doc=None,mode='delete',width='all'):
    prior=load()
    counts=Counter()
    started=perf_counter()
    with done.TRACE.open(encoding='utf8') as certs:
        for split in ('delete','all'):
            for name,p,g,cs,cls,questions in c.real(split):
                if p.n==0:continue
                item=json.loads(next(certs))
                assert name==item['id'] and item['split']==split
                assert item['positions']==[x.pos for x in cs]
                if doc and (doc!=name or mode!=split):continue
                rev={v:k for k,v in p.names.items()}
                for label,record in item['rows'].items():
                    if doc and label!=width:continue
                    goals=g if label=='all' else g[:int(label)]
                    targets=[rev[x] for x in goals]
                    keep=record['keep']
                    cuts=record['cuts']
                    assert 0<=keep<1<<len(cs) and all(0<x<1<<len(cs) for x in cuts)
                    original=cert.offline_replay(cls,cs,targets,keep,cuts)
                    lower=cert.min_cardinality(cuts,keep.bit_count())
                    upper,steps=cert.independent_upper(p,goals,keep,original)
                    assert lower==record['lower_visits'] and upper==record['upper_visits']
                    violation=record['violation']
                    if violation is not None:
                        assert violation&record['low']==0
                        cert.offline_replay(cls,cs,targets,keep,[violation])
                    else:
                        assert record['low'].bit_count()==keep.bit_count()
                        cert.independent_upper(p,goals,record['low'],original)
                    counts.update(cases=1,lower_tests=lower,upper_tests=upper,upper_steps=steps,witnesses=len(cuts))
                    counts[split+'_'+label+'_kept']+=keep.bit_count()
                    counts[split+'_'+label+'_failures']+=violation is not None
                    if doc:
                        entries=lambda mask:[x.export() for j,x in enumerate(cs) if mask&(1<<j)]
                        selected=list(dict.fromkeys(p.goals))
                        print(json.dumps(dict(name=name,domain=split,width=label,distinct_goals=len(goals),
                            necessary_or_selected=entries(keep),witnesses=[entries(x) for x in cuts],
                            two_order_failure=entries(violation) if violation is not None else None,
                            upper_branches=upper,lower_branches=lower),indent=1))
                if doc:return
        assert next(certs,None) is None
    if doc:raise KeyError('Missing document or domain')
    assert counts['cases']==5476
    for split,width in product(('delete','all'),('1','4','8','all')):
        totals=prior['data'][split]['totals'][width]
        assert counts[split+'_'+width+'_kept']==totals['two_cert']['kept']
        assert counts[split+'_'+width+'_failures']==totals['low']['failed']
    print(json.dumps(dict(verified=counts,elapsed=perf_counter()-started,process=m.guard()),indent=1))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--doc')
    parser.add_argument('--domain',choices=['delete','all'],default='delete')
    parser.add_argument('--width',choices=['1','4','8','all'],default='all')
    args=parser.parse_args()
    verify(args.doc,args.domain,args.width)
