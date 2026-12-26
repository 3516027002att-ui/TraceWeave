"""True unannounced raw-question arrivals after the frozen trials. Exploratory only."""
from collections import Counter,defaultdict
import datetime,json,sys,random
from pathlib import Path
import confirm_main as m
import confirm_aggregate as agg
import confirm_transfer as transfer
import robust_prune as prune
import robust_stream as stream
a=m.a
r=m.r
x=m.x
f=m.f
DIR=a.BASE
LOCK=DIR/'confirm_online_lock.json'
OUT=DIR/'confirm_online_results.json'
TRACE=DIR/'confirm_online_trace.jsonl'
ARMS=('pair','proof','hybrid')
SEED=784396
def config():
    assert json.loads(transfer.LOCK.read_text(encoding='utf8'))['protocol']==transfer.config()
    return dict(code=a.digest(Path(__file__)),primary_lock=a.digest(m.LOCK),adaptation_lock=a.digest(transfer.LOCK),
        references=[a.digest(p) for p in [m.TRACE,transfer.TRACE,m.OUT,transfer.OUT]],seed=SEED,
        design='Exploratory post hoc live arrivals. No pre-registered future queries or target counts. Online consumer receives raw source once then question strings one at a time, never any labels or references. Return every original four-state answer plus current joint optimum tuple of native token locations and operators, including duplicate and dual queries. Unknown outside signed graph yields U. Source tokenization, parsing, compilation, question parsing, solve, packet materialization included. No simulator transport, JSON, file I/O or tokenizer startup. Three shuffled repetitions per document. Recheck every original answer and each distinct-prefix mask offline against prior exact frozen trace. Same eligibility.',
        proof='Singleton and unrestricted bounds packed; new signed goals only. Cache positive and negative formulas. Simplify previous error diagram by setting newly mandatory controls to zero and discard nonconstant atom cache on that transition. Solve exact new optimum over remaining free bits. Do not assume any previous extra retained location mandatory. Cyclic goals get least-fixed-point evaluation on a closed subgraph. Pair baseline shares its full packed proof table and interval cache. Hybrid uses full cube for n<=10, proof otherwise. Threshold chosen post hoc using D2; no confirmation claim.',
        repetitions=m.REPS,methods=list(ARMS),domains=['delete','all'])
class Shared:
    def __init__(self,p,arm):
        self.p=p
        self.mode='cube' if arm=='hybrid' and p.n<=10 else 'proof' if arm=='hybrid' else arm
        self.keep=0
        self.mandatory=0
        self.root=0
        self.all_goals=[]
        self.recalls=0
        self.delta=0
        self.splits=0
        self.rechecks=0
        if self.mode=='cube':
            n=p.n
            size=1<<n
            self.one=one=(1<<size)-1
            self.columns=[]
            for i in range(n):
                k=1<<i
                z=((1<<k)-1)<<k
                k*=2
                while k<size:
                    z|=z<<k
                    k*=2
                self.columns.append(z)
            self.marks,_=r.propagate(p,one,self.columns,lambda u,x,y:x|y if u else x&y,lambda x:one^x)
            self.wrong=[(v^one) if v&1 else v for v in self.marks]
            self.planes=[]
        elif self.mode=='pair':
            self.wrong,self.marks,_=x.packed(p,True)
            self.last=None
            self.z=None
        else:
            self.wrong,self.marks,_,stable=x.joint_bounds(p)
            self.back=x.incoming(p)
            self.cache={i:self.marks[i]&1 for i in stable}
            self.b=None
            self.active=set()

    def cube(self,g):
        bad=self.root|self.wrong[g]|self.wrong[g^1]
        if bad==self.root:return self.keep
        if not self.planes:
            for v in self.columns:
                j=0
                while v:
                    if j==len(self.planes):
                        self.planes.append(v)
                        break
                    self.planes[j],v=self.planes[j]^v,self.planes[j]&v
                    j+=1
        for j,z in enumerate(self.columns):bad|=(bad<<(1<<j))&z
        self.root=bad
        safe=self.one^bad
        for v in reversed(self.planes):
            if y:=safe&v:safe=y
        return ((1<<self.p.n)-1)^(safe.bit_length()-1)

    def pair(self,g):
        p=self.p
        self.all_goals.append(g)
        bad=self.root|self.wrong[g]|self.wrong[g^1]
        if bad!=self.root or self.last is None:
            self.mandatory,k,_=stream.low_from_packed(p.n,bad)
            self.root=bad
        else:k=self.last
        if k!=self.last:
            self.z,_=r.propagate(p,7,[0 if k&(1<<i) else 4 for i in range(p.n)],
                                lambda u,x,y:x|y if u else x&y,lambda z:5 if z else 7)
            self.last=k
        todo=self.all_goals if self.keep&~k else [g]
        if all(self.z[a] in (0,7) and self.z[a^1] in (0,7) for a in todo):return k
        self.rechecks+=1
        return prune.residual(p,self.all_goals,self.mandatory)[0]

    def diagram(self):
        if self.b is None:self.b=r.BDD(self.p.n)
        return self.b
    def formula(self,a):
        if a in self.cache:return self.cache[a]
        if a in self.active:return None
        self.active.add(a)
        total=0
        unknown=False
        for h,slot,parts,_ in self.back[a>>1]:
            free=slot>=0 and not self.mandatory&(1<<slot)
            if not free and a!=h:continue
            gate=1
            missing=False
            for y,k in parts:
                u=self.formula(y)
                if k>=0 and not self.mandatory&(1<<k):
                    v=self.formula(y^1)
                    if u is None or v is None:u=None
                    elif u!=v:
                        b=self.diagram()
                        u=b.union(b.intersect(b.inv(b.flips[k]),u),b.intersect(b.flips[k],v))
                if u is None:missing=True
                elif not u:
                    gate=0
                    break
                elif u!=1:gate=u if gate==1 else self.b.intersect(gate,u)
                if not gate:break
            if not gate:continue
            if missing:
                unknown=True
                continue
            if free:
                b=self.diagram()
                guard=b.flips[slot]
                if h==a:guard=b.inv(guard)
                gate=guard if gate==1 else b.intersect(gate,guard)
            if gate==1:total=1
            elif gate:total=gate if not total else self.b.union(gate,total)
            if total==1:break
        self.active.remove(a)
        if total!=1 and unknown:return None
        self.cache[a]=total
        return total

    def restrict(self,root,fixed):
        b=self.b
        memo={0:0,1:1}
        def visit(u):
            if u not in memo:
                i=b.var[u]
                lo=visit(b.lo[u])
                memo[u]=lo if fixed&(1<<i) else b.node(i,lo,visit(b.hi[u]))
            return memo[u]
        return visit(root)

    def proof(self,g):
        old=self.root
        diff=((self.wrong[g]|self.wrong[g^1])>>1)&~self.mandatory
        if diff:
            self.mandatory|=diff
            if self.b is not None:
                self.cache={a:z for a,z in self.cache.items() if z<2}
                if self.root:
                    self.delta+=1
                    self.root=self.restrict(self.root,diff)
        u=self.formula(g)
        v=self.formula(g^1)
        if u is None or v is None:
            self.splits+=1
            b=self.diagram()
            q,_=x.slice_program(self.p,self.back,[g],self.mandatory)
            for bit in r.lowbits(self.mandatory):b.flips[bit.bit_length()-1]=0
            _,new,*_=r.diagram(q,[g],b)
            self.root=b.union(self.root,new)
        elif u>=2 or v>=2:
            b=self.b
            for z in (u,v):
                if z>=2:self.root=b.union(self.root,b.inv(z) if b.zero[z] else z)
        if not self.root:return self.mandatory
        if self.root==old:
            self.recalls+=1
            return self.keep|self.mandatory
        self.rechecks+=1
        return self.mandatory|self.b.optimal(self.root)
    def update(self,goal):
        if self.mode=='cube':self.keep=self.cube(goal)
        elif self.mode=='pair':self.keep=self.pair(goal)
        else:self.keep=self.proof(goal)
        return self.keep

def process(text,qstream,tok,scope,arm):
    start=m.now()
    cls,spans=f.parse_theory(text)
    enc=tok.encode(text,add_special_tokens=False)
    cs,_=f.candidates(text,cls,spans,enc)
    if scope=='delete':cs=[c for c in cs if c.delete]
    p=f.Program(cls,cs,{})
    common=m.now()-start
    engine=Shared(p,arm)
    # Neither the engine nor this consumer observes future questions, counts or labels.
    seen=set()
    outputs=[]
    history=[]
    last=0
    locs=()
    signed=engine.marks
    first=0
    for question in qstream:
        atom=f.parse_sentence(question)[1]
        pos=p.names.get(atom)
        label=0 if pos is None else (signed[pos]&1)|((signed[pos^1]&1)<<1)
        key=atom[:3]
        if key not in seen:
            seen.add(key)
            val=engine.keep if pos is None else engine.update(pos&~1)
            if val!=last:
                locs=tuple((cs[j].pos,'-' if cs[j].delete else '+') for j in range(p.n) if val&(1<<j))
                last=val
            history.append(val)
        outputs.append((label,locs))
        if not first:first=m.now()-start
    return (outputs,history),dict(common=common,first=first,total=m.now()-start),dict(mode=engine.mode,
        delta=engine.delta,recalls=engine.recalls,splits=engine.splits,rechecks=engine.rechecks)

def trial(doc,tok,scope,ref,rng):
    texts=tuple(v['question'] for v in doc['questions'].values())
    keys=list(ARMS)
    samples=defaultdict(lambda:defaultdict(list))
    outputs={}
    work={}
    failures={}
    for _ in range(m.REPS):
        rng.shuffle(keys)
        for arm in keys:
            if arm in failures:continue
            try:
                answer,ts,stats=process(doc['theory'],iter(texts),tok,scope,arm)
            except (r.Limit,RecursionError) as e:
                failures[arm]=str(e)
                continue
            if arm in outputs:assert answer==outputs[arm]
            outputs[arm]=answer
            work[arm]=stats
            for k,v in ts.items():samples[arm][k].append(v)
    assert outputs
    labels=[('Unknown',True,False,'Conflict').index(q['answer']) for q in doc['questions'].values()]
    # Compare every answer and check the full sequence of optimum masks from the earlier trace.
    expected=next(iter(outputs.values()))
    assert labels==[y[0] for y in expected[0]],doc['id']
    assert ref['each_kept']==expected[1],doc['id']
    for arm,output in outputs.items():assert output==expected,(doc['id'],arm)
    med={arm:{k:m.median(v) for k,v in samples[arm].items()} for arm in outputs}
    return dict(n=ref['n'],questions=len(labels),distinct=len(expected[1]),caps=failures,work=work,times=med)
def run():
    assert config()==json.loads(LOCK.read_text(encoding='utf8'))['protocol']
    m.guard()
    tok=m.tokenizers.Tokenizer.from_file(str(a.TOKEN))
    rng=random.Random(SEED)
    out=dict(lock=a.digest(LOCK))
    with TRACE.open('w',encoding='utf8',newline='\n') as trace:
        for kind,path,ref in [('depth-2',m.TRACE,m.OUT),('birds-electricity',transfer.TRACE,transfer.OUT)]:
            info,payload=m.data.load(kind)
            if kind=='birds-electricity':
                transfer.adapt()
                assert info==json.loads(ref.read_text())['dataset']['source']
            else:assert info==json.loads(ref.read_text())['datasets'][kind]['source']
            totals=defaultdict(Counter)
            pairs=defaultdict(list)
            bad=[]
            with path.open(encoding='utf8') as previous:
                for j,doc in enumerate(m.data.docs(payload)):
                    if j%200==0:print(kind,j,m.guard(),flush=True)
                    old=json.loads(next(previous))
                    assert old['hash']==m.data.key(doc) and old['id']==doc['id']
                    for scope,z in old['scopes'].items():
                        res=trial(doc,tok,scope,z,rng)
                        trace.write(json.dumps(dict(id=old['id'],dataset=kind,scope=scope,**res),separators=(',',':'))+'\n')
                        t=totals[scope]
                        t.update(docs=1,questions=res['questions'],distinct=res['distinct'])
                        if res['caps']:bad.append([old['id'],scope,res['caps']])
                        for arm,w in res['work'].items():
                            t.update({arm+'_'+k:v for k,v in w.items() if k!='mode'})
                            t.update({arm+'_'+k:v for k,v in res['times'][arm].items()})
                        for arm in ('proof','hybrid'):
                            if arm in res['times'] and 'pair' in res['times']:
                                for phase in ('common','first','total'):
                                    pairs[scope+'_'+arm+'_'+phase].append((res['times'][arm][phase],res['times']['pair'][phase]))
                assert next(previous,None) is None
            trace.flush()
            stats={k:agg.compare(x,bootstrap=k.endswith('_total')) for k,x in pairs.items()}
            out[kind]=dict(totals=totals,matched=stats,caps=bad)
            print(kind,totals,bad[:3])
    out.update(trace=a.digest(TRACE),end=m.guard())
    a.write(OUT,out)
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        assert not LOCK.exists()
        a.write(LOCK,dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol=config()))
        print(a.digest(LOCK))
    elif sys.argv[1]=='run':run()
    else:raise ValueError()
