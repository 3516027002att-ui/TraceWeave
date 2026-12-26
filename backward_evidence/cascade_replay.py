"""Exploratory paired replay on frozen causal features. No backbone imports.

python -B -u resource_run.py resource_cascade_fit.json cascade_replay.py freeze
python -B -u resource_run.py resource_cascade_test.json cascade_replay.py test

Subcommand freeze never reads held-out feature rows or the earlier score reports.
The synthetic dataset has been seen before this analysis. Do not treat as preregistered.
"""
from __future__ import annotations
import os
THREADS=('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','RAYON_NUM_THREADS')
for k in THREADS:os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import sys,json,hashlib,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits,threadpool_info
import scope_readout as sr
from scope import OUT,CACHE,LAYERS,digest,encode
from probe import DEFAULT
for k in THREADS:os.environ[k]='1'

FROZEN=OUT/'cascade_frozen.json'
REPORT=OUT/'cascade_results.json'
LOW=(4,8)
HIGH=16
FIXED=(4,8,12,16,24)
T=( -2., 0., .025, .05, .075, .10, .125, .15, .20, .25, .30, .35, .4, .45,
    .50, .55, .60, .65, .70, .75, .80, .85, .9, .95, 1., 1.25, 1.5, 2., 1e6 )
PROTOCOL={
 'analysis':'Exploratory after prior fixed-layer experiments on these same test sets. No new threshold fit on dev or test.',
 'low':LOW,'fixed':FIXED,'reference':HIGH,'thresholds':T,
 'folds':'Training only: vote and ruling template id parity define four quadrants. Fit the diagonally opposite one. Pool out-of-fold predictions. Refit heads on all training rows.',
 'exit':'Both signs opposite and min absolute score >= threshold. -2 means no gating. 1e6 triggers deep for every pair.',
 'search':'Enumerate gate threshold pairs. Row gate continues all positions. Relation gate continues only both vote clauses if ruling clear. If ruling uncertain, continue whole input. A deep ruling requires deep prefix state.',
 'feasibility':'vs 16: pooled chain decrease <=1pp, raw four signs decrease <=2pp, max single quadrant chain decrease <=3pp; minimize shared four-branch MAC then prioritize more hits and smaller thresholds.',
 'abstain':'After routing, minimum of both pair confidences; select widest coverage with train OOF chain precision>=99%, graph precision>=95%, at least 10% answered; else reject all. Each threshold refit only on OOF.',
 'dictionary':'Separate baseline. Accept only if all four masked role-specific clauses seen with consistent labels and >=2 distinct masked-away names in the training rows. Unknowns abstain or go to full 16. Not an entailment certificate.',
 'fixed_budget':'Randomize by complete four-way family between two fixed-depth policies, probabilities by token-only test costs. Pair maximizes training OOF expected chain then graph, not test performance. Report expectation.',
 'units':'One MAC = one multiply-add. Symbolic useful work, unpadded causal recurrent evaluation, no model wall-time claims. Adds projected attention, Gated DeltaNet recurrent contractions and outer update, MLP, convolution, and L2/head dot products. Counts dictionary lookups separately. Excludes elementwise ops, normalization outside head, softmax, state decay multiplications, graph parser and scheduling. No LM head.',
 'deployment':'All four variants of a single token-identical prefix are simultaneously available. No sharing across prefix families. Reuse requires same context, model/version, positions, and sufficient prefix cache. No sharing isolated clauses with contextual prefixes.',
 'metrics':'chain=correct ranked source and signed selected vote; strict=chain plus both ruling signs; graph=all four signs. Four signs unforced. Precision on accepted, coverage and correct fraction over all reported separately.'
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')

def files():
    return {str(p.name):sha(p) for p in [Path(__file__),OUT/'scope.py',OUT/'scope_readout.py',
                                     OUT/'scope_dec_features.json',DEFAULT/'config.json',DEFAULT/'tokenizer.json']}

def check_model():
    m=json.loads((DEFAULT/'config.json').read_text(encoding='utf8'))
    expected={'hidden_size':1024,'intermediate_size':3584,'linear_key_head_dim':128,
      'linear_num_key_heads':16,'linear_num_value_heads':16,'linear_value_head_dim':128,
      'linear_conv_kernel_dim':4,'head_dim':256,'num_attention_heads':8,'num_key_value_heads':2,
      'full_attention_interval':4,'attn_output_gate':True}
    assert all(m[k]==v for k,v in expected.items())
    assert m['layer_types']==(['linear_attention']*3+['full_attention'])*6
    return expected

# A cycle of 4 layers consists of three recurrent blocks and one full-attention block.
D=1024
MLP=3*D*3584
DELTA_PROJ=MLP+D*(6144+2048+16+16+2048)+6144*4
DELTA=DELTA_PROJ+3*16*128*128
FULL=MLP+D*(4096+512+512+2048)
PAIR=2*(2*D)  # 2 anchors, squared norm plus normalized dot
def cost(n,layer,pairs=0):
    assert layer%4==0
    # QK and PV products at each causal pair, all 8 query heads.
    return layer//4*((3*DELTA+FULL)*n+2048*n*(n+1))+pairs*PAIR

def cv_folds(ds):
    t=ds.template[:ds.train]%2
    folds=2*t[:,0]+t[:,1]
    for i in range(4):
        a,b=np.flatnonzero(folds==3-i),np.flatnonzero(folds==i)
        assert all(not(set(ds.template[a,j])&set(ds.template[b,j])) for j in (0,1))
        assert np.all(b.reshape(-1,16)[:,0]%16==0)
    return folds

def get_scores(ds,fit):
    # All training rows are held out when scored in calibration. No scoring head sees the template ids.
    groups=cv_folds(ds)
    n=ds.train if fit else ds.n
    scores={}
    for layer in FIXED:
        mem=np.load(CACHE/'scope_dec.npy',mmap_mode='r')
        h=mem[LAYERS['dec'].index(layer),:n]
        y=np.empty((n,4),dtype=np.float64)
        for off,truth in ((0,ds.vote),(2,ds.ruling)):
            x=h[:,off:off+2]
            if fit:
                for k in range(4):
                    ii,jj=np.flatnonzero(groups==3-k),np.flatnonzero(groups==k)
                    head=sr.fit(x[ii],truth[ii],len(ii))
                    y[jj,off:off+2]=sr.predict(x[jj],head)
            else:
                head=sr.fit(x,truth,ds.train)
                y[:,off:off+2]=sr.predict(x,head)
        assert np.isfinite(y).all()
        scores[layer]=y
        del x,h,mem
        print('calibrate' if fit else 'replay',layer,flush=True)
    return scores

def signs(x):
    return x>sr.EPS

def conf(x):
    # A same-sign pair is logically invalid under this finite grammar.
    return np.where(signs(x).sum(1)==1,np.abs(x).min(1),-1.)

class Work:
    def __init__(self,ds,scores,ix,require_equal=True):
        self.ix=ix
        self.n=len(ix)
        self.r=np.arange(self.n)
        self.score={k:v[ix] for k,v in scores.items()}
        self.vote=ds.vote[ix]
        self.ruling=ds.ruling[ix]
        self.join=ds.join[ix]
        self.y=ds.y[ix]
        self.source=ds.source[ix]
        self.template=ds.template[ix]
        self.folds=2*(self.template[:,0]%2)+(self.template[:,1]%2)
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(DEFAULT/'tokenizer.json'))
        enc=encode(tok,'dec',[ds.rows[i] for i in ix])
        self.full=np.array([len(t) for t,p in enc],dtype=np.int64)
        self.pre=np.array([p[1]+1 for t,p in enc],dtype=np.int64)
        self.chars=np.array([len(ds.rows[i].text) for i in ix],dtype=np.int64)
        groups=defaultdict(list)
        for j,(t,p) in enumerate(enc):
            groups[(int(ix[j])//16,tuple(t[:p[1]+1]))].append(j)
        assert all(len(g)==4 for g in groups.values())
        self.family=np.asarray(list(groups.values()))
        self.first=self.family[:,0]
        self.delta={}
        for l,h in self.score.items():
            v=h[self.family,:2]
            self.delta[l]=float(abs(v-v[:,:1]).max())
            if require_equal:assert np.array_equal(signs(v),np.broadcast_to(signs(v[:,:1]),v.shape))
            # Reuse is explicitly simulated, including the values used for gating.
            if require_equal:h[self.family,:2]=v[:,:1]
        self.cost_fixed={l:self.macs(l,None,None,None) for l in FIXED}

    def correct(self,s):
        pick=(s[:,3]-s[:,2]>sr.EPS).astype(int)
        src=self.join[self.r,pick]
        source=src==self.source
        answer=signs(s[self.r,src])==self.y
        vote=signs(s[:,:2])==self.vote
        rule=signs(s[:,2:])==self.ruling
        chain=source&answer
        return dict(chain=chain,strict=chain&rule.all(1),graph=vote.all(1)&rule.all(1),answer=answer,
                    source=source,vote0=vote[:,0],vote1=vote[:,1],ruling0=rule[:,0],ruling1=rule[:,1])

    def macs(self,low,need_pre,need_tail,redo):
        # full - pre includes attention from every suffix query into the entire prefix.
        p=cost(self.pre,low,1)
        t=cost(self.full,low,2)-p
        if need_pre is not None:
            assert (need_tail<=need_pre).all()
            k=HIGH if redo else HIGH-low
            hp=cost(self.pre,k,1)
            ht=cost(self.full,k,2)-hp
            p=p+hp*need_pre
            t=t+ht*need_tail
        # One root prefix per family. Reuse requires retaining the prefix states of each invoked block.
        return {'share4':int(p[self.family].max(1).sum()+t.sum()),'independent':int(p.sum()+t.sum())}

    def run(self,low,mode,tv,ta):
        v=self.score[low]
        uncertain_v=conf(v[:,:2])<tv
        uncertain_a=conf(v[:,2:])<ta
        pre=uncertain_v|uncertain_a
        tail=uncertain_a if mode=='relation' else pre
        y=v.copy()
        y[pre,:2]=self.score[HIGH][pre,:2]
        y[tail,2:]=self.score[HIGH][tail,2:]
        return y,pre,tail

    def gate_search(self,low,mode):
        base=self.correct(self.score[HIGH])
        best=None
        for tv in T:
            for ta in T:
                s,p,t=self.run(low,mode,tv,ta)
                q=self.correct(s)
                if q['chain'].mean()<base['chain'].mean()-.01:continue
                if q['graph'].mean()<base['graph'].mean()-.02:continue
                diffs=[float(q['chain'][self.folds==k].mean()-base['chain'][self.folds==k].mean()) for k in range(4)]
                if min(diffs)<-.03:continue
                cost4=self.macs(low,p,t,False)['share4']
                criterion=(cost4,-q['chain'].sum(),-q['graph'].sum(),tv,ta)
                if best is None or criterion<best[0]:
                    best=(criterion,{'low':low,'mode':mode,'vote_threshold':tv,'ruling_threshold':ta,
                                     'oof_chain_change_by_quadrant':diffs})
        assert best is not None
        return best[1]

    def reject_search(self,s):
        q=self.correct(s)
        for t in T:
            accept=self.accept(s,t)
            if accept.mean()>=.1 and q['chain'][accept].mean()>=.99 and q['graph'][accept].mean()>=.95:
                return t
        return 1e6

    def accept(self,s,t):
        return np.minimum(conf(s[:,:2]),conf(s[:,2:]))>=t

    def stats(self,s,accepted=None):
        if accepted is None:accepted=np.ones(self.n,bool)
        q=self.correct(s)
        count=int(accepted.sum())
        sizes=accepted.reshape(-1,16)
        all16=(q['chain']&accepted).reshape(-1,16).all(1)
        out={'accepted':count,'rejected':self.n-count,'coverage':float(count/self.n),
             'all16_answered':int(sizes.all(1).sum()),'all16_chain':int(all16.sum()),
             'hits':{k:int((x&accepted).sum()) for k,x in q.items()},
             'precision':{k:float(x[accepted].mean()) if count else None for k,x in q.items()},
             'chain_yield':float((q['chain']&accepted).mean()),'graph_yield':float((q['graph']&accepted).mean())}
        bins=[]
        for a,b in np.unique(self.template,axis=0):
            use=(self.template[:,0]==a)&(self.template[:,1]==b)
            answered=accepted&use
            bins.append(dict(templates=[int(a),int(b)],rows=int(use.sum()),accepted=int(answered.sum()),
                   hits=int((q['chain']&answered).sum()),graph=int((q['graph']&answered).sum())))
        out['worst_pair_yield']=min(x['hits']/x['rows'] for x in bins)
        reached=[x for x in bins if x['accepted']]
        out['observed_pairs']=len(bins)
        out['answered_pairs']=len(reached)
        out['worst_answered_pair']=min(reached,key=lambda x:x['hits']/x['accepted']) if reached else None
        out['macro_pair_yield']=float(np.mean([x['hits']/x['rows'] for x in bins]))
        return out

    def meta(self):
        return dict(rows=self.n,worlds=self.n//16,families=len(self.family),branches=4,chars=int(self.chars.sum()),
                 independent_tokens=int(self.full.sum()),shared_tokens=int(self.full.sum()-self.pre.sum()+self.pre[self.first].sum()),
                 avg_prefix_fraction=float(self.pre.sum()/self.full.sum()),max_score_prefix_spread=self.delta,
                 # Prefix state size to support concurrent branch continuation, not a measured peak.
                 recurrent_fp32_bytes_per_16layer_prefix=12*16*128*128*4,
                 kv_bf16_max_bytes_per_16layer_prefix=int(self.pre.max()*4*2*2*256*2),
                 conv_bf16_bytes_per_16layer_prefix_upper=12*4*6144*2,
                 low_exit_bf16_max_bytes_per_full_sequence=int(self.full.max()*1024*2))

    def fixed(self,l,t):
        s=self.score[l]
        return dict(mac=self.cost_fixed[l],stats=self.stats(s),selective=self.stats(s,self.accept(s,t)))

    def route(self,g,t):
        l=g['low']
        s,p,a=self.run(l,g['mode'],g['vote_threshold'],g['ruling_threshold'])
        raw=self.macs(l,p,a,False)
        redo=self.macs(l,p,a,True)
        base=self.cost_fixed[HIGH]
        hits=self.correct(s)['chain']
        ref=self.correct(self.score[HIGH])['chain']
        return dict(mac=raw,mac_recompute=redo,saved={k:1-raw[k]/base[k] for k in raw},
                 saved_recompute={k:1-redo[k]/base[k] for k in redo},
                 continued_prefixes=int(p[self.family].any(1).sum()),continued_full_rows=int(a.sum()),
                 prefix_only_rows=int((p&~a).sum()),early_rows=int((~p).sum()),
                 ref_right_route_wrong=int((ref&~hits).sum()),route_right_ref_wrong=int((hits&~ref).sum()),
                 stats=self.stats(s),selective=self.stats(s,self.accept(s,t)))

def fit_protocol(ds):
    scores=get_scores(ds,True)
    work=Work(ds,scores,ds.ix['train'])
    frozen={'hashes':files(),'config':check_model(),'protocol':PROTOCOL,'data_hash':digest(ds.rows),
            'training_work':work.meta(),'routes':{},'fixed':{}}
    for l in FIXED:
        t=work.reject_search(work.score[l])
        frozen['fixed'][str(l)]={'reject':t,'calibration':work.fixed(l,t)}
    for low in LOW:
        for mode in ['relation','row']:
            g=work.gate_search(low,mode)
            x,_,_=work.run(low,mode,g['vote_threshold'],g['ruling_threshold'])
            t=work.reject_search(x)
            record=dict(gate=g,reject=t,calibration=work.route(g,t))
            frozen['routes'][mode+str(low)]=record
            print(mode,low,g,t,record['calibration']['saved'],flush=True)
    key=lambda k:frozen['routes'][k]['calibration']['mac']['share4']
    frozen['primary']=min(frozen['routes'],key=key)
    write(FROZEN,frozen)
    print('frozen',frozen['primary'],sha(FROZEN))

def mixture(frozen,fixed,budget):
    # Choose a prior over fixed-depth runs. Only workload lengths and OOF outcomes used in selection.
    c={l:fixed[l]['mac']['share4'] for l in FIXED}
    def quality(k,metric):
        return frozen['fixed'][str(k)]['calibration']['stats']['precision'][metric]
    options=[]
    for i in FIXED:
        if c[i]>budget:continue
        for j in FIXED:
            if j<i:continue
            p=min(1.,(budget-c[i])/(c[j]-c[i])) if j>i else 0.
            acc=[(1-p)*quality(i,k)+p*quality(j,k) for k in ('chain','graph')]
            options.append(((*acc,-(1-p)*c[i]-p*c[j]),i,j,p))
    if not options:return None
    _,i,j,p=max(options)
    def expected(k):
        return (1-p)*fixed[i]['stats']['precision'][k]+p*fixed[j]['stats']['precision'][k]
    return dict(depths=[i,j],p_high=p,expected_mac=(1-p)*c[i]+p*c[j],
                expected_chain=expected('chain'),expected_graph=expected('graph'))

def lookup(ds,work):
    observations=defaultdict(lambda:defaultdict(set))
    for i in ds.ix['train']:
        for j,c in enumerate(ds.rows[i].candidates):
            observations[(j//2,sr.mask(c))][int((ds.vote if j<2 else ds.ruling)[i,j%2])].add(ds.rows[i].keys[j])
    seen={k:next(iter(v)) for k,v in observations.items() if len(v)==1 and len(next(iter(v.values())))>=2}
    m=np.array([[seen.get((j//2,sr.mask(c)),-1) for j,c in enumerate(ds.rows[i].candidates)] for i in work.ix])
    known=(m!=-1).all(1)
    s=np.where(known[:,None],m*2.-1.,work.score[HIGH])
    # Separate branch/tail costs if some siblings are known.
    p=cost(work.pre,HIGH,1)*(~known)
    t=(cost(work.full,HIGH,2)-cost(work.pre,HIGH,1))*(~known)
    return dict(train_patterns=len(seen),lookups=work.n*4,matched_rows=int(known.sum()),only=work.stats(s,known),
            backoff16=work.stats(s),backoff_mac={'independent':int(p.sum()+t.sum()),
                          'share4':int(p[work.family].max(1).sum()+t.sum())})

def isolated(ds,work,mode):
    # Independent model passes already produced by clause_cost.py. No lower-state sharing.
    path=CACHE/f'local_dec_{mode}.npz'
    if not path.exists():return None
    with np.load(path) as data:
        slots=data['idx'][work.ix]
        sizes=data['sizes']
        signs=data['scores'][slots]
        for i,index in zip(work.ix,slots):
            assert all((sr.mask(c).replace('□','甲') if mode=='canonical' else c)+'。'==txt
                      for c,txt in zip(ds.rows[i].candidates,data['vocabulary'][index]))
        per_clause=cost(sizes,8)+PAIR//2
        cold=int(per_clause[slots].sum())
        within=sum(int(per_clause[np.unique(slots[g])].sum()) for g in work.family)
        return dict(cache_sha256=sha(path),independent_mac=cold,within_four_family_mac=within,
                    groups_of_four=len(work.family),stats=work.stats(signs))

def evaluate(ds):
    f=json.loads(FROZEN.read_text(encoding='utf8'))
    assert files()==f['hashes'] and digest(ds.rows)==f['data_hash'] and check_model()==f['config']
    scores=get_scores(ds,False)
    results={'frozen_sha256':sha(FROZEN),'data_hash':f['data_hash'],'primary':f['primary'],
             'threadpools':[p['num_threads'] for p in threadpool_info()],'splits':{}}
    for name in ('dev','names','paraphrase','scope'):
        work=Work(ds,scores,ds.ix[name])
        fixed={l:work.fixed(l,f['fixed'][str(l)]['reject']) for l in FIXED}
        out={'work':work.meta(),'fixed':fixed,'routes':{},'lookup':lookup(ds,work),
             'isolated':{mode:isolated(ds,work,mode) for mode in ('canonical','literal')}}
        for k,g in f['routes'].items():
            rec=work.route(g['gate'],g['reject'])
            rec['within_budget_mix']=mixture(f,fixed,rec['mac']['share4'])
            out['routes'][k]=rec
        results['splits'][name]=out
        z=out['routes'][f['primary']]
        print(name,z['saved'],z['stats']['hits'],z['selective']['accepted'],flush=True)
    write(REPORT,results)

def main():
    assert len(sys.argv)==2 and sys.argv[1] in ('freeze','test')
    with threadpool_limits(limits=1):
        assert all(p['num_threads']==1 for p in threadpool_info())
        ds=sr.Data()
        if sys.argv[1]=='freeze':
            fit_protocol(ds)
        else:
            evaluate(ds)

if __name__=='__main__':main()
