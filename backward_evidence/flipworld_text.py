"""Warm raw text to explicit state bytes with common parser and tokenizer."""
import flipworld_main as m
import flipworld_logic as f
import flipworld_audit as a
import sys,json,random,statistics
from collections import Counter,defaultdict
from time import perf_counter_ns as now
from tokenizers import Tokenizer
OUT=a.BASE/'flipworld_text_results.json'
LOCK=a.BASE/'flipworld_text_lock.json'
SEED=39177
def config():
    m.verify()
    return dict(audit=a.digest(a.LOCK),main=a.digest(m.LOCK),script=a.digest(a.BASE/'flipworld_text.py'),seed=SEED,
                condition='After benchmark. Same seen split, all questions and all 0/1/2 native polarity edits. 3 shuffled rounds per theory per arm, warm tokenizer. Include parsing, tokenizing, locating edits, grounding, world setup, inference and explicit output. Shared scalar vs simultaneous with identical state bytes, no file reads or validation in timing. No alternate-text tokenization during timing.',
                reporting='Sum per-theory medians, raw round totals, latency percentiles and win counts. Additional source removal control validation via independent replay for all originals, singles and world ID divisible by 23 for pairs.')
def invoke(d,tok,arm):
    text=d['theory']
    cls,sp,q=f.prepare(d)
    enc=tok.encode(text,add_special_tokens=False)
    cs,_=f.candidates(text,cls,sp,enc)
    p=f.Program(cls,cs,q)
    if arm=='scalar':return f.conventional(p,list(f.worlds(p.n)),p.goals)
    return f.unpack(f.solve(p),p.goals)
def verify_drop(d,src,checks):
    cls,sp,q=f.prepare(d)
    cs=[f.Change(*r[:5],r[5]=='-') for r in src['edits']]
    p=f.Program(cls,cs,q)
    states=f.solve(p,drop=True)
    for j,w in enumerate(f.worlds(len(cs))):
        if len(w)==2 and j%23:continue
        omit={cs[i].source for i in w}
        actual=a.replay(cls,[x for x in cls if x not in omit])
        predicted={v for v,k in p.names.items() if states[1][k] & (1<<j)}
        assert predicted==actual
        checks['drop_'+str(len(w))]+=1
        checks['drop_query']+=len(q)
def run():
    assert json.loads(LOCK.read_text(encoding='utf8'))==config()
    t0=now()
    if a.mem()['available']<670*2**20:raise MemoryError()
    tok=Tokenizer.from_file(str(a.TOKEN))
    start=now()
    rng=random.Random(SEED)
    arms=['scalar','mask']
    totals={k:[0]*3 for k in arms}
    medians=defaultdict(list)
    checks=Counter()
    with a.INDEX.open(encoding='utf8') as fi:
        for i,(d,row) in enumerate(zip(a.read(),fi,strict=True)):
            if i%200==0:
                sample=a.mem()
                print(i,sample)
                if sample['rss']>165*2**20 or sample['available']<370*2**20:raise MemoryError()
            ref=None
            samples=defaultdict(list)
            for rep in range(3):
                rng.shuffle(arms)
                for arm in arms:
                    t=now()
                    out=invoke(d,tok,arm)
                    dt=now()-t
                    if ref is None:ref=out
                    else:assert out==ref
                    del out
                    totals[arm][rep]+=dt
                    samples[arm].append(dt)
            src=json.loads(row)
            assert src['id']==d['id']
            masks=[(int(x,16),int(y,16)) for x,y in src['q'].values()]
            for state,(x,y) in zip(ref,masks,strict=True):
                assert len(state)==src['worlds']
                assert all(s==((x>>j)&1)+2*((y>>j)&1) for j,s in enumerate(state))
                checks['answers']+=len(state)
            verify_drop(d,src,checks)
            for name in arms: medians[name].append(statistics.median(samples[name]))
            checks['faster_mask']+=medians['mask'][-1]<medians['scalar'][-1]
    assert checks['answers']==3557586
    sums={name:sum(ms) for name,ms in medians.items()}
    def qtile(seq,p):
        return sorted(seq)[round(p*(len(seq)-1))]
    percentiles={k:{str(p):qtile(ms,p) for p in (.5,.9,.95,.99)} for k,ms in medians.items()}
    out=dict(lock=a.digest(LOCK),elapsed=(now()-t0)/1e9,load=(start-t0)/1e9,end=a.mem(),
             checks=checks,sums_ns=sums,rounds_ns=totals,per_doc_ns=percentiles,speed=sums['scalar']/sums['mask'])
    a.write(OUT,out)
    print(out)
if __name__=='__main__':
    if sys.argv[1]=='freeze':a.write(LOCK,config())
    elif sys.argv[1]=='run':run()
    else:raise ValueError(sys.argv)
