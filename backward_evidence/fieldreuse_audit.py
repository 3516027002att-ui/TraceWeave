"""Replay the fixed candidate pools without reading answers or support labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import sys, json, hashlib, psutil
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter_ns as ns
from reusepool_extract import scan, checks
from fieldreuse_logic import (tokenizer, prepare, CAP, KINDS, send, record, locations,
                              lazy, encode, flatten, Fields, question)
BASE=Path(__file__).resolve().parent
REF=json.loads((BASE/'reusepool_results.json').read_bytes())

def stream(folder):
    path=folder/'fieldreuse_rank.tmp'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==REF['measure']['ranking_sha']
    with path.open(encoding='utf8') as f:
        for d in scan():
            uid,r=json.loads(next(f))
            assert uid==d['id']
            yield uid,d['question'],d['context'],r
        assert not f.read()

class Bill:
    def __init__(self,tk):
        self.tk=tk
        self.normalizer=tk.normalizer
        self.count=Counter()
        self.trace=[]
    def encode(self,s,add_special_tokens):
        assert add_special_tokens is False
        e=self.tk.encode(s,add_special_tokens=False)
        self.count.update(calls=1,native_ids=len(e),bytes_in=len(s.encode()))
        self.trace.append(s)
        return e
    def get_added_tokens_decoder(self):
        return self.tk.get_added_tokens_decoder()

def expand(parts):
    return [x for (ids,offs),shift in parts for x in ids],flatten(parts)

def stress(tk,ready):
    items=['','a',' ', '  ','A ','!','abc!',' mr','abcd\t','f\ne','2','1','…','é',
           '\u00a0','¼','e\u0301','中','🚀','<|im_end|>', '<', '<think>',"'s", "'ve",
           '\r\n', '\u200b','\u2029','\u3000','가','\u0301','\u200d',
           '👩\u200d💻','가','\\','A\x00','Z\u0315\u0300','한','\ufffd','🧩',
           '\ufeff','\u3001','<|im_start|>','…\t','\u212b','\u202f']
    tally=Counter()
    events=Counter()
    issues=[]
    for a,b in product(items,repeat=2):
        # Cause a body cache hit with changed title length and normalization.
        c=dict(title=[a,'other text'],sentences=[[b,b],[b]])
        s=record(c,0,0)
        p=s.index('\t',6)
        naive=encode(tk,s[:p],0)[0]+encode(tk,s[p:],0)[0]
        if naive!=encode(tk,s,0)[0]:
            tally['unsafe_no_guard']+=1
            if len(issues)<3:issues.append([s,naive,encode(tk,s,0)[0]])
        base=lazy(tk,b,c,[0,1,2],CAP,'floor')
        full=encode(tk,base[2],True)
        assert full[0]==base[1]
        for m in KINDS:
            y=send(tk,ready,b,c,[0,1,2],mode=m,offsets=True,
                   events=events if m=='joint' else None)
            assert base==y[:3] and (y[1],y[3])==full,(m,a,b)
            tally['verified_packets']+=1
        tally['pairs']+=1
    f=Fields(tk,ready,'joint',True,events)
    for i,j in ((10,0),(0,85),(11,123456)):
        s=f'E\t{i}\t{j}\tx\ty\n'
        assert expand(f.row(s,(i,j)))==encode(tk,s,True)
    for budget in ((0,0),(2,500),(255,3),(5,15),(6,16),(20,32),(3_000,9999)):
        for m in KINDS:
            y=send(tk,ready,'',c,[0,1,2],budget,m,True)
            assert lazy(tk,'',c,[0,1,2],budget,'floor')==y[:3]
            assert encode(tk,y[2],True)==(y[1],y[3])
            tally['budget_cases']+=1
    return dict(counts=tally,joint_events=events,examples=issues)

def audit(folder):
    tk=tokenizer()
    start=Bill(tk)
    ready=prepare(start)
    for (i,j),z in ready[0].items():
        assert encode(tk,f'E\t{i}\t{j}',True)==z
    forced=stress(tk,ready)
    print('stress',forced['counts'],checks(),flush=True)
    costs={m:Bill(tk) for m in KINDS}
    logs={m:Counter() for m in KINDS}
    delivered=Counter()
    full_checks=Counter()
    all_events=Counter()
    packet=hashlib.sha256()
    native_trace=hashlib.sha256()
    guard_floor=Counter()
    qstat={m:Counter() for m in KINDS}
    for num,(uid,q,c,r) in enumerate(stream(folder),1):
        loc=locations(c)
        g=Fields(tk,ready,'joint',True,all_events)
        rows=[]
        for i,j in loc:
            s=record(c,i,j)
            direct=encode(tk,s,True)
            assert expand(g.row(s,(i,j)))==direct,(uid,i,j)
            rows.append((s,direct))
            full_checks['rows']+=1
        instrument=costs['floor']
        instrument.trace.clear()
        baseline=lazy(instrument,q,c,r,CAP,'floor',guard_floor)
        selected,ids,msg=baseline
        assert instrument.trace[0]==question(q)
        wanted=instrument.trace[1:]
        assert len(wanted)==len(set(wanted))
        spans=encode(tk,msg,True)
        assert ids==spans[0]
        assert msg==question(q)+''.join(rows[k][0] for k in selected)
        assert send(tk,ready,q,c,r,CAP,'floor',True)==(*baseline,spans[1])
        delivered.update(questions=1,rows=len(selected),ids=len(ids),bytes=len(msg.encode()),
                         attempted=len(wanted),over_budget=len(wanted)-len(selected))
        packet.update(len(msg.encode()).to_bytes(4,'big')+msg.encode())
        native_trace.update(json.dumps([uid,selected,spans],separators=(',',':')).encode()+b'\n')
        for m in KINDS[1:]:
            billed=costs[m]
            billed.trace.clear()
            seen=[]
            def check(k,s,parts,ok):
                assert rows[k]==(s,expand(parts)),(m,uid,k)
                assert ok==(k in selected)
                seen.append(s)
            v=send(billed,ready,q,c,r,CAP,m,True,logs[m],check)
            assert seen==wanted
            assert v==(*baseline,spans[1])
            # Repeat with ID-only, including verification of every native call.
            again=Bill(tk)
            assert send(again,ready,q,c,r,CAP,m)==baseline
            assert again.trace==billed.trace
            qstat[m].update(questions=1,attempts=len(seen),all_traces_equal=1)
        if num%600==0:
            print('checked',num,'peak',checks(),'available',round(psutil.virtual_memory().available/2**20),flush=True)
    assert delivered['questions']==3692 and full_checks['rows']==153030
    assert packet.hexdigest()==REF['tokens']['packet_sha']
    assert guard_floor==REF['tokens']['costs']
    assert all(guard_floor[k]==n for k,n in costs['floor'].count.items())
    for m in KINDS[1:]:
        assert all(logs[m][k]==guard_floor[k] for k in ('byte_skips','bound_skips'))
    return dict(setup=start.count,number_checks=len(ready[0]),stress=forced,full_checks=full_checks,
                all_events=all_events,delivered=delivered,packet=packet.hexdigest(),
                trace_sha=native_trace.hexdigest(),floor=guard_floor,
                methods={m:dict(costs=b.count,events=logs[m],checks=qstat[m]) for m,b in costs.items()},
                peak_mib=checks())

if __name__=='__main__':
    assert __debug__
    folder=Path(sys.argv[1])
    p=psutil.Process()
    if hasattr(p,'cpu_affinity'):
        try:p.cpu_affinity([p.cpu_affinity()[-2 if len(p.cpu_affinity())>1 else 0]])
        except psutil.Error:pass
    result=audit(folder)
    (folder/'fieldreuse_audit.json').write_text(json.dumps(result,indent=1),encoding='utf8')
    print('PASS',result['methods'],result['peak_mib'],flush=True)
