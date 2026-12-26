"""CPU-only audit. Independent receiver gets bytes and the public catalogue."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[key]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import psutil
PROC=psutil.Process()
PROC.cpu_affinity([PROC.cpu_affinity()[-2]])
from time import perf_counter_ns as now, process_time
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from functools import reduce
from operator import or_
import random,json,platform,sys
import tokenizers
import retain_text as rt
import retain_oracle as oracle
from retain_plan import BASE,FROZEN,plan,TOKENIZER
OUT=BASE/"retain_results.json"
ALL=2**256-1

def rows_compatible(choices):
    return {x:sum(1<<i for i,c in enumerate(choices) if c==x) for x in set(choices)}

class Receiver:
    """Unconditional inverse image of transmitted observations only.

    Never use the algorithm's choice of subset as an encoding channel. Both
    positions and values must match in a public candidate, but it need not
    have emitted that same evidence under the encoder's tie-breaking rule.
    """
    def __init__(self,code,worlds,encodings):
        self.code=code
        texts,answers=zip(*worlds)
        self.strings=texts
        self.chars=[rows_compatible(col) for col in zip(*texts,strict=True)]
        self.tokens=[rows_compatible(col) for col in zip(*(e.ids for e in encodings),strict=True)]
        self.answers=[]
        for j in range(16):
            lookup=rows_compatible([vals[j] for vals in answers])
            self.answers.append([lookup[vals[j]] for vals in answers])

    def receive(self,wire,native):
        if len(wire)<2 or wire[0]!=self.code or len(wire)!=2+wire[1]*4: raise ValueError("frame")
        table=self.tokens if native else self.chars
        compatible=ALL
        for i in range(2,len(wire),4):
            pos=wire[i]
            data=wire[i+1:i+4]
            val=int.from_bytes(data,"little") if native else data.decode("utf8")
            compatible &= table[pos][val]
        return compatible

    def truth_set(self,which,world):
        out=ALL
        for i in which: out &= self.answers[i][world]
        return out

def encode(code,text,e,positions):
    positions=sorted(positions)
    char=bytearray([code,len(positions)])
    native=bytearray([code,len(positions)])
    aligned={a:j for j,(a,b) in enumerate(e.offsets) if b==a+1}
    for i in positions:
        assert text[i] in "已未"
        char.append(i)
        char.extend(text[i].encode("utf8"))
        j=aligned[i]
        native.append(j)
        native.extend(e.ids[j].to_bytes(3,"little"))
    return bytes(char),bytes(native)

def tiny(code,doc,mask):
    """Schema ID, one bitmask, then value bits in canonical atom order."""
    bits=[]
    for i in range(8):
        if mask&(1<<i):
            bits.append((doc.observations>>i)&1)
    message=bytes([code,mask])+sum(x<<j for j,x in enumerate(bits)).to_bytes((len(bits)+7)//8,"little")
    assert len(message)==(3 if mask else 2)
    return message

def solve(text_doc,subset,leaves,tab):
    v=text_doc.observations
    sub=rt.union_queries(subset)
    opt,edges=rt.symbolic(sub,v,leaves)
    brute,raw=rt.brute(sub,v)
    bit,nstates=rt.packed(sub,v,tab)
    if opt!=brute or edges!=raw or bit!=opt[0]:
        raise AssertionError((opt,brute,edges,raw,bit))
    return {"joint":opt[0],"path":rt.path(sub,v),"point":rt.point(sub,v),"bitset":bit,
            "first":(1<<opt[0].bit_count())-1,"all_independent_atoms":255},dict(
            cube_checks=sum(len(leaves[q]) for q in sub), exhaustive_world_checks=256,
            scalar_exhaustive_checks=256*len(sub),bitset_states=nstates,
            minimal_wrong_masks=len(edges),max_joint_change=max(x.bit_count() for x in edges),
            minimal_certificates=len(opt), optimal_certificates=sum(m.bit_count()==opt[0].bit_count() for m in opt))

def workload():
    for k in (1,4,8,16):
        yield f"repeat_{k}",(0,)*k
        yield f"mixed_{k}",tuple(range(k))

def audit(code,tok,examples,failures):
    worlds=list(oracle.universe(code))
    texts,truth=zip(*worlds)
    assert len(set(texts))==256
    questions=oracle.questions(code)
    t0=now()
    docs=[]
    for text in texts:
        try:docs.append(rt.parse(text))
        except ValueError:docs.append(None)
    parse_ns=now()-t0
    total=Counter(worlds=len(worlds), parse_ns=parse_ns, rejected=docs.count(None))
    if code==3:
        assert total["rejected"]==256
        return dict(totals=total)
    assert total["rejected"]==0
    assert len({d.signature for d in docs})==1
    assert len({d.observations for d in docs})==256
    t0=now()
    encodings=[tok.encode(text,add_special_tokens=False) for text in texts]
    total["tokenization_ns"]=now()-t0
    total["char_len"]=len(texts[0])
    total["full_utf8"]=len(texts[0].encode("utf8"))
    total["native_len"]=len(encodings[0].ids)
    rx=Receiver(code,worlds,encodings)
    total["varying_chars"]=sum(len(c)>1 for c in rx.chars)
    total["varying_tokens"]=sum(len(c)>1 for c in rx.tokens)
    assert total["varying_chars"]==total["varying_tokens"]==11
    t0=now()
    expr=rt.all_questions(docs[0])
    compiled={q:rt.leaves(q) for q in expr}
    total["compile_ns"]=now()-t0
    total["precomputed_cubes"]=sum(map(len,compiled.values()))
    t0=now()
    tab=rt.index(expr)
    total["precomputed_table_cells"]=256*len(expr)
    total["table_ns"]=now()-t0
    metrics=defaultdict(Counter)
    costs=defaultdict(Counter)
    distances=defaultdict(Counter)
    for row,(text,doc,enc,answers) in enumerate(zip(texts,docs,encodings,truth)):
        group=tuple(doc.queries[q] for q in questions)
        v=doc.observations
        assert set(doc.queries)==set(questions)
        for j,q in enumerate(group):
            result=rt.read(q,v)
            assert (result[0] if len(q)==1 else result)==answers[j]
            total["answers_verified"]+=1
        allpos=tuple(sorted(i for loc in doc.positions for i in loc))
        assert allpos==tuple(i for i,c in enumerate(rx.chars) if len(c)==2)
        assert all(a==b for a,b in zip([text[i] for i in allpos],[c for c in text if c in "已未"]))
        # The blind baseline sends all fixed content (signs removed). Its
        # observation class is all worlds because all other characters agree.
        assert all(len(rx.chars[i])==1 for i,c in enumerate(text) if c not in "已未")
        held={}
        def observe(mask):
            if mask in held:return held[mask]
            if mask=="all_signs":ps=allpos
            elif mask=="blind":ps=()
            else:ps=tuple(x[0] for i,x in enumerate(doc.positions) if mask&(1<<i))
            a,b=encode(code,text,enc,ps)
            consistent=rx.receive(a,False)
            assert consistent==rx.receive(b,True) and consistent&(1<<row)
            if isinstance(mask,int):
                assert consistent.bit_count()==1<<(8-mask.bit_count())
                compact=tiny(code,doc,mask)
                bits=iter((int.from_bytes(compact[2:],"little")>>i)&1 for i in range(mask.bit_count()))
                assert compact[:2]==bytes([code,mask])
                assert all(next(bits)==int(text[loc[0]]=="已") for i,loc in enumerate(doc.positions) if mask&(1<<i))
                z=len(compact)
            else:z=0
            if mask=="blind":
                n=len(text)-11
                record=(consistent,n,len(enc.ids)-11,1+3*n,1+3*(len(enc.ids)-11),0)
            else:record=(consistent,len(ps),len(ps),len(a),len(b),z)
            held[mask]=record
            total["verified_wire_pairs"]+=1
            return record
        def record(name,which,certs,stats):
            truthmask=rx.truth_set(which,row)
            costs[name].update(stats)
            costs[name]["rows"]+=1
            for mode,k in dict(**certs,all_signs="all_signs",blind="blind").items():
                admissible,char_n,tok_n,nbytes,tbytes,z=observe(k)
                bad=admissible&~truthmask
                stat=metrics[name+"/"+mode]
                stat.update(dict(rows=1,ambiguous=int(bool(bad)),compatible=admissible.bit_count(),
                     wrong_compatible=bad.bit_count(),char_n=char_n,tok_n=tok_n,
                     utf8_frame=nbytes,native_frame=tbytes,compact_frame=z,
                     missing_source=int(bool(admissible&~rx.answers[1][row])),
                     missing_scope=int(bool(admissible&~rx.answers[14][row])),
                     missing_trace=int(bool(admissible&~rx.answers[15][row])),
                     missing_verdict=int(bool(admissible&~rx.answers[0][row]))))
                if bad and mode not in ("point","first","blind"):
                    failures.append((code,row,name,mode))
                if bad and mode=="point" and name=="q00":
                    closest=None
                    while bad:
                        alt=(bad&-bad).bit_length()-1
                        d=(docs[alt].observations^v).bit_count()
                        if closest is None or (d,alt)<closest:closest=(d,alt)
                        bad&=bad-1
                    d,alt=closest
                    distances[name][d]+=1
                    assert d>=2
                    if "joint_failure" not in examples:
                        m=certs["joint"]
                        examples["joint_failure"]=dict(text=text,alternative=texts[alt],
                            query=questions[0],truth=answers[0],incorrect=truth[alt][0],
                            fixed_point=[a[0] for i,a in enumerate(doc.positions) if k&(1<<i)],
                            fixed_optimal=[a[0] for i,a in enumerate(doc.positions) if m&(1<<i)],
                            changed=[i for i,(a,b) in enumerate(zip(text,texts[alt])) if a!=b],
                            changed_axes=d)
                if not bad and name=="q00" and mode=="joint" and admissible&~rx.answers[1][row]:
                    alt=((admissible&~rx.answers[1][row])&-(admissible&~rx.answers[1][row])).bit_length()-1
                    if "source_mismatch" not in examples:
                        examples["source_mismatch"]=dict(text=text,compatible=texts[alt],
                            trace=answers[15],other=truth[alt][15],fixed=[a[0] for i,a in enumerate(doc.positions) if k&(1<<i)])
        singles=[]
        for j in range(16):
            m,s=solve(doc,(group[j],),compiled,tab)
            singles.append((m,s))
            record(f"q{j:02}",(j,),m,s)
        for name,which in workload():
            selected=tuple(group[j] for j in which)
            m,s=solve(doc,selected,compiled,tab)
            m["per_question_union"]=reduce(or_,(singles[j][0]["joint"] for j in which),0)
            s.update(dict(independent_signs=sum(singles[j][0]["joint"].bit_count() for j in which),
                         independent_cube_checks=sum(singles[j][1]["cube_checks"] for j in which),
                         independent_scalar_checks=sum(singles[j][1]["scalar_exhaustive_checks"] for j in which),
                         independent_world_checks=256*len(which),
                         independent_frames=sum(observe(singles[j][0]["joint"])[3] for j in which)))
            record(name,which,m,s)
    return dict(totals=total,by_method=metrics,costs=costs,nearest_failure=distances,questions=questions)

def timing():
    # Public, fixed selection. Identical sources and query sets in every round.
    worlds=list(oracle.universe(0))
    docs=[rt.parse(worlds[(73*i+7)%256][0]) for i in range(32)]
    ask=oracle.questions(0)
    expr=rt.all_questions(docs[0])
    compiled={q:rt.leaves(q) for q in expr}
    tab=rt.index(expr)
    result={}
    methods=("brute","bitset","path","symbolic","independent_path","independent_symbolic")
    rng=random.Random(731)
    for name,which in workload():
        requests=tuple(docs[0].queries[ask[j]] for j in which)
        values=[d.observations for d in docs]
        def run(method):
            check=0
            for v in values:
                if method=="independent_symbolic":
                    check+=sum(rt.symbolic(q,v,compiled)[0][0] for q in requests)
                elif method=="independent_path":
                    check+=sum(rt.path(q,v) for q in requests)
                else:
                    q=rt.union_queries(requests)
                    if method=="brute":check+=rt.brute(q,v)[0][0]
                    if method=="bitset":check+=rt.packed(q,v,tab)[0]
                    if method=="path":check+=rt.path(q,v)
                    if method=="symbolic":check+=rt.symbolic(q,v,compiled)[0][0]
            return check
        samples=defaultdict(list)
        chk={}
        for trial in range(5):
            order=list(methods)
            rng.shuffle(order)
            for method in order:
                t0=now()
                value=run(method)
                elapsed=(now()-t0)/len(values)/1000
                samples[method].append(elapsed)
                if method in chk:assert chk[method]==value
                chk[method]=value
        assert chk["brute"]==chk["bitset"]==chk["symbolic"]
        result[name]={m:dict(us_per_doc_median=median(x),samples=x) for m,x in samples.items()}
    return result

def main():
    started=now()
    cpu=process_time()
    locked=json.loads(FROZEN.read_text(encoding="utf8"))
    stamp=locked.pop('utc')
    assert locked==plan()
    expected=json.loads((BASE/'retain_eval_lock.json').read_text(encoding="utf8"))
    assert expected=={p.name:sha256(p.read_bytes()).hexdigest() for p in [FROZEN,Path(__file__)]}
    t0=now()
    tok=tokenizers.Tokenizer.from_file(str(TOKENIZER))
    load_ns=now()-t0
    print("Loaded tokenizer, MiB",PROC.memory_info().rss/2**20,flush=True)
    failures=[]
    examples={}
    all_schemas={}
    for code in range(4):
        all_schemas[code]=audit(code,tok,examples,failures)
        print(code,all_schemas[code]['totals'],flush=True)
    assert not failures
    timings=timing()
    report={"frozen_at":stamp,"fingerprints":expected,"python":sys.version,
          "tokenizers_version":tokenizers.__version__, "platform":platform.platform(),
          "cpu_affinity":PROC.cpu_affinity(), "load_ns":load_ns,
          "schemas":all_schemas,"timings":timings,"examples":examples,"failures":failures,
          "duration_s":(now()-started)/1e9,"process_cpu_s":process_time()-cpu,
          "peak_wset_mib":getattr(PROC.memory_info(),"peak_wset",0)/2**20}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=1),encoding="utf8")
    print(OUT,report['duration_s'],report['peak_wset_mib'],flush=True)

if __name__=="__main__":main()
