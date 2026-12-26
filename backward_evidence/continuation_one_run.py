"""D5 exploratory one-supplement experiment. All documents independently rechecked."""
from collections import Counter,defaultdict
from time import perf_counter_ns as clock
import json
import continuation_one as o
import continuation_main as m
import robust_cases as rc
import flipworld_audit as a
import future_verify as v

OUT=a.BASE/'continuation_one_results.json'
TRACE=a.BASE/'continuation_one_trace.jsonl'
def record(p):
    t=clock()
    k,why,stats=o.one(p)
    elapsed=clock()-t
    name={i:list(x) for x,i in p.names.items()}
    return dict(keep=k,cuts=list(why),inputs={str(i):[name[x] for x in b] for i,b in why.items() if b}),stats,elapsed

def main():
    assert __debug__
    assert a.digest(m.PREFIX)==json.loads(m.RUN.read_text(encoding='utf8'))['trace']
    old=iter(v.records(m.PREFIX))
    summary={}
    begin=clock()
    with TRACE.open('w',encoding='utf8',newline='\n') as out:
        for split in ['delete','all']:
            totals,work,audit=Counter(),Counter(),Counter()
            examples=defaultdict(list)
            for j,(inp,doc) in enumerate(zip(rc.real(split),a.read(),strict=True)):
                if j%200==0:print(split,j,m.guards())
                key,p,goals,cs,cls,qs=inp
                if not p.n:continue
                rec=next(old)
                assert (key,split)==(rec['id'],rec['split']) and doc['id']==key
                assert [list(x.export()) for x in cs]==rec['edits']
                item,st,ns=record(p)
                rec['rows']['one']=item
                at=clock()
                checks=o.verify_one(doc,rec)
                checks['elapsed_ns']=clock()-at
                sizes=[rec['rows'][k]['keep'].bit_count() for k in ('given','atoms','one','compatible','any')]
                assert sorted(sizes)==sizes
                _,lo,n,hi,_=sizes
                x=rec['rows']['atoms']['keep']
                y=item['keep']
                z=rec['rows']['compatible']['keep']
                totals.update(documents=1,n=p.n,given=sizes[0],atoms=lo,one=n,compatible=hi,any=sizes[-1],ns=ns,
                   deletion=sum(c.delete and bool(y>>i&1) for i,c in enumerate(cs)),
                   none=int(not y),full=int(n==p.n),strict_lo=int(n>lo),strict_hi=int(n<hi),
                   mid=int(lo<n<hi),removed_lo=(x&~y).bit_count(),removed_high=(y&~z).bit_count(),
                   removed_lo_docs=bool(x&~y),removed_high_docs=bool(y&~z),cuts=len(item['cuts']),
                   input_witnesses=len(item['inputs']),joint=sum(i.bit_count()>1 for i in item['cuts']))
                work.update(st)
                audit.update(checks)
                for e,test in [('middle',lo<n<hi),('small',n>lo),('large',n<hi),('swapped',x&~y or y&~z)]:
                    if test and len(examples[e])<5:examples[e].append([key,sizes])
                row=dict(id=key,split=split,one=item,work=st,proof=checks,sizes=sizes,elapsed_ns=ns)
                out.write(json.dumps(row,separators=(',',':'))+'\n')
            print(split,totals,work,audit,examples)
            summary[split]=dict(totals=totals,work=work,audit=audit,examples=examples)
    assert next(old,None) is None
    a.write(OUT,dict(exploratory=True,summary=summary,trace=a.digest(TRACE),previous=a.digest(m.PREFIX),
               code={k:a.digest(a.BASE/(k+'.py')) for k in ('continuation_one','continuation_one_run','future_verify',
               'continuation_fast','continuation_logic','continuation_main')},seconds=(clock()-begin)/1e9))
if __name__=='__main__':main()
