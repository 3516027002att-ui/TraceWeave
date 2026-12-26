"""Fixed-budget CPU probes for scope.py. Only manually generated grammar semantics.

Run: python -B -u resource_run.py resource_readout_scope.json scope_readout.py baseline tiny mac dec
     python -B -u resource_run.py resource_readout_scope_qwen7.json scope_readout.py qwen7

Train-only feature dictionaries and ridge fits. Chosen layers maximize dev chain
or dev end accuracy respectively, breaking ties toward the cheaper layer. Report
all layers as diagnostics. The two structured heads see polarity labels on four
clauses plus a supplied entity parser. The direct end head sees one answer.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='2'
import hashlib, json, sys, time, re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scope import generate, digest, OUT, CACHE, SPLITS, LAYERS, AXES

FILE=OUT/'scope_results.json'
EPS=1e-9
HEADS=('vote','ruling','end')
TESTS=('names','paraphrase','scope')

def mean(a):
    return float(np.mean(a))

class Data:
    def __init__(self):
        self.rows=generate()
        self.n=len(self.rows)
        self.r=np.arange(self.n)
        self.ix={s:np.array([i for i,r in enumerate(self.rows) if r.split==s]) for s in SPLITS}
        self.train=len(self.ix['train'])
        assert np.array_equal(self.r[:self.train],self.ix['train'])
        for split,idx in self.ix.items():
            for gid,ii in enumerate(idx.reshape(-1,16)):
                assert all(self.rows[j].group==gid for j in ii)
                assert tuple(self.rows[j].axes for j in ii)==AXES
        # join is computed from keys parsed out of the text (no gold labels).
        self.join=np.array([[r.keys[:2].index(k) for k in r.keys[2:]] for r in self.rows])
        self.vote=np.array([[r.axes[0],1-r.axes[0]] for r in self.rows],int)
        self.ruling=np.array([[r.axes[1],1-r.axes[1]] for r in self.rows],int)
        self.y=np.array([r.y for r in self.rows])
        self.source=np.array([r.keys[:2].index(r.source) for r in self.rows])
        self.template=np.array([r.template for r in self.rows])
        assert np.array_equal(self.join[self.r,self.ruling.argmax(1)],self.source)
        assert np.array_equal(self.vote[self.r,self.source],self.y)
        self.anchor_lengths=np.array([r.positions for r in self.rows])+1
        self.clause_lengths=np.array([[len(c) for c in r.candidates] for r in self.rows])
        self.inventories={}
        for s,ix in self.ix.items():
            raw=set()
            templates=[set(),set()]
            for i in ix:
                for j,c in enumerate(self.rows[i].candidates):
                    raw.add(c)
                    templates[j//2].add(mask(c))
            self.inventories[s]=(raw,*templates)

    def targets(self):
        return (self.vote,self.ruling,self.y)

    def decode(self,raw):
        v,a,z=raw
        # Never pass labels or template ids to prediction. Ranking assumes
        # one accepted party. Thresholding does not impose unique positive vote.
        pred_v=(v>EPS).astype(int)
        pred_a=(a>EPS).astype(int)
        chosen=(a[:,1]-a[:,0]>EPS).astype(int)
        src=self.join[self.r,chosen]
        ans=pred_v[self.r,src]
        ranked_vote=(v[:,1]-v[:,0]>EPS).astype(int)
        return dict(v=pred_v,a=pred_a,src=src,ans=ans,end=(z>EPS).astype(int),
                    ranked_ans=(ranked_vote==src).astype(int))

    def evaluate(self,raw):
        v,a,z=raw
        pred=self.decode(raw)
        sv=pred['v']==self.vote
        sa=pred['a']==self.ruling
        ok=pred['ans']==self.y
        source=pred['src']==self.source
        chain=ok&source
        both_v=sv.all(1)
        both_a=sa.all(1)
        graph=both_a&both_v
        strict_chain=both_a&chain
        assert (graph<=strict_chain).all() and (strict_chain<=chain).all()
        assert (both_a<=source).all()
        return dict(vote=sv.mean(1),ruling=sa.mean(1),vote_both=both_v,ruling_both=both_a,
                    source=source,with_gold_source=sv[self.r,self.source],answer=ok,chain=chain,
                    strict_chain=strict_chain,graph=graph,end=pred['end']==self.y,
                    wrong_source_right_answer=ok&~source,ranked_answer=pred['ranked_ans']==self.y,
                    ranked_chain=(pred['ranked_ans']==self.y)&source,
                    tie_vote=np.abs(v[:,0]-v[:,1])<=EPS,tie_ruling=np.abs(a[:,0]-a[:,1])<=EPS,
                    invalid_vote_count=pred['v'].sum(1)!=1,invalid_ruling_count=pred['a'].sum(1)!=1)

    def summarize(self,ev,ix):
        assert len(ix)%16==0 and np.all(ix.reshape(-1,16)[:,0]%16==0)
        vals={k:mean(x[ix]) for k,x in ev.items()}
        for k in ('answer','chain','strict_chain','graph','end'):
            mat=ev[k][ix].reshape(-1,16)
            vals[k+'_all16']=mean(mat.all(1))
            vals[k+'_groups_passed']=int(mat.all(1).sum())
            vals[k+'_hits']=int(mat.sum())
            if k in ('chain','end'):
                # Swap one meaning-bearing axis at a time, checking BOTH labels.
                for label,axis in [('vote',8),('ruling',4),('order',2),('name',1)]:
                    lo=np.arange(16)[np.arange(16)&axis==0]
                    vals[k+'_'+label+'_pair']=mean(mat[:,lo]&mat[:,lo^axis])
        vals['groups']=len(ix)//16
        return vals

    def template_detail(self,ev,split):
        ix=self.ix[split]
        out={}
        for col,key in enumerate(('vote','ruling')):
            subset={}
            for tid in np.unique(self.template[ix,col]):
                jj=ix[self.template[ix,col]==tid]
                rec=self.rows[jj[0]]
                subset[str(tid)]={'phrases':[mask(x) for x in rec.candidates[2*col:2*col+2]],
                                  'groups':len(jj)//16,**{k:mean(ev[k][jj]) for k in
                                  (key,key+'_both','source','answer','chain','graph','end')}}
            out[key]=subset
        bins={}
        for i,j in np.unique(self.template[ix],axis=0):
            jj=ix[(self.template[ix,0]==i)&(self.template[ix,1]==j)]
            bins[f'{i},{j}']={'groups':len(jj)//16,**{k:mean(ev[k][jj]) for k in
                               ('answer','chain','graph','end')}}
        out['template_pairs']=bins
        out['macro_observed_pairs']={k:mean([v[k] for v in bins.values()]) for k in
                                            ('answer','chain','graph','end')}
        return out

    def report(self,raw,detail=False):
        ev=self.evaluate(raw)
        res={s:self.summarize(ev,ix) for s,ix in self.ix.items()}
        if detail:
            res['template_details']={s:self.template_detail(ev,s) for s in TESTS}
        return res

def mask(text):
    return re.sub(r'.(?=组)','□',text)

def prepare(data,normalize):
    x=np.array(data,dtype=np.float64,copy=True,order='C')
    x=x.reshape(-1,x.shape[-1])
    assert np.isfinite(x).all()
    if normalize:
        x/=np.sqrt(np.einsum('ij,ij->i',x,x)).clip(min=1e-9)[:,None]
    return x

def fit(data,truth,n,normalize=True):
    x=prepare(data[:n],normalize)
    y=truth[:n].reshape(-1).astype(np.float64)*2.-1.
    assert y.mean()==0 and len(x)==len(y)
    mu=x.mean(0)
    x-=mu
    m,d=x.shape
    scale=np.sqrt(np.einsum('ij,ij->',x,x)/m).clip(min=1e-6)
    x/=scale
    # The dual uses at most 3,072 training items per head, even for Qwen-7B.
    dual=m<d
    g=x@x.T if dual else x.T@x
    g.flat[::len(g)+1]+=1.
    right=y if dual else x.T@y
    sol=cho_solve(cho_factor(g.T,overwrite_a=True,check_finite=False),right,check_finite=False)
    w=(x.T@sol if dual else sol)/scale
    return w,-float(mu@w),normalize

def predict(data,head):
    w,b,normalize=head
    score=np.empty(data.shape[:-1],dtype=np.float64)
    for start in range(0,len(score),384):
        sub=slice(start,start+384)
        x=prepare(data[sub],normalize)
        score[sub]=(x@w+b).reshape(score[sub].shape)
    assert np.isfinite(score).all()
    return score

def chunks(h):
    return h[:,:2],h[:,2:],h[:,3]

def fit_parts(ds,parts,normalize=True):
    heads=[]
    scores=[]
    for x,y in zip(parts,ds.targets()):
        head=fit(x,y,ds.train,normalize)
        heads.append(head)
        scores.append(predict(x,head))
    return scores,heads

def char_features(strings,n,high):
    # Counts, not a probability model. Train-only vocabulary, unseen grams ignored.
    def grams(s):
        return Counter(s[j:j+k] for k in range(1,high+1) for j in range(len(s)+1-k))
    vocab={g:i for i,g in enumerate(sorted({g for s in strings[:n] for g in grams(s)}))}
    x=np.zeros((len(strings),len(vocab)),dtype=np.float32)
    for i,s in enumerate(strings):
        for g,c in grams(s).items():
            if g in vocab:
                x[i,vocab[g]]=c
    return x

def baseline(ds):
    res={}
    for name,high,redact in [('char1',1,False),('char13',3,False),('char13_mask',3,True)]:
        parts=[]
        for j in (0,2,None):
            strings=([r.text for r in ds.rows] if j is None else
                     [s for r in ds.rows for s in r.candidates[j:j+2]])
            if redact:
                strings=[mask(s) for s in strings]
            x=char_features(strings,ds.train*(1 if j is None else 2),high)
            parts.append(x if j is None else x.reshape(ds.n,2,-1))
        raw,heads=fit_parts(ds,parts)
        if high==1:
            assert np.all(np.ptp(raw[-1].reshape(-1,16),axis=1)<EPS)
        res[name]={'features':[len(h[0]) for h in heads],'scores':ds.report(raw,detail=name=='char13')}
        print(name,short(res[name]['scores']),flush=True)
        if high==1:
            assert all(res[name]['scores'][s]['end']==0.5 for s in SPLITS)
    for name,mat in [('local_length',ds.clause_lengths),('char_positions',ds.anchor_lengths)]:
        raw,_=fit_parts(ds,chunks(mat[...,None]),normalize=False)
        res[name]={'features':[1,1,1],'scores':ds.report(raw)}
    return res

def short(res):
    return {s:[round(res[s][k],4) for k in ('vote','ruling','end','answer','chain','graph','chain_all16')]
            for s in ('dev',*TESTS)}

def count_inventory(ds):
    out={}
    train=ds.inventories['train']
    for s,v in ds.inventories.items():
        counts={}
        for label,values,learned in zip(('exact_clauses','masked_votes','masked_rules'),v,train):
            counts[label]={'unique':len(values),'also_in_train':len(values&learned)}
        ix=ds.ix[s]
        counts['groups']=len(ix)//16
        counts['distinct_template_pairs']=len(set(ds.rows[i].template for i in ix))
        for j,name in enumerate(('vote','ruling')):
            train_vocab=train[j+1]
            counts['masked_'+name+'_lookup_coverage']=mean([mask(clause) in train_vocab for i in ix
                                       for clause in ds.rows[i].candidates[2*j:2*j+2]])
        counts['anchor_char_positions_constant_per_group']=mean(
            (np.ptp(ds.anchor_lengths[ix].reshape(-1,16,4),axis=1)==0).all(1))
        out[s]=counts
    return out

def selected(ds,scores):
    # Validation is independent of all test splits, and there is one selection per task.
    val={}
    for l,raw in scores.items():
        ev=ds.evaluate(raw)
        val[l]={k:int(ev[k][ds.ix['dev']].sum()) for k in ('chain','end','graph')}
    choose=lambda key:min(scores,key=lambda l:(-val[l][key],l))
    a,b=choose('chain'),choose('end')
    joint=[*scores[a][:2],scores[b][2]]
    return a,b,joint

def template_cv(ds,h):
    """Exploratory validation: each row predicted once with both template families held out.

    Keep all 16 matched variants in a fold. In split (u,v), fit only on the
    complementary training quadrant. This deliberately discards cross-terms;
    otherwise one of the two exact surface families would leak into fit.
    """
    t=ds.template[:ds.train]%2
    out=[np.zeros(y.shape,dtype=np.float64) for y in ds.targets()]
    seen=np.zeros(ds.train,dtype=np.int8)
    for u,v in ((0,0),(0,1),(1,0),(1,1)):
        iv=np.flatnonzero((t[:,0]==u)&(t[:,1]==v))
        it=np.flatnonzero((t[:,0]!=u)&(t[:,1]!=v))
        assert len(it) and len(iv) and np.all(iv.reshape(-1,16)[:,0]%16==0)
        assert all(not (set(ds.template[iv,k])&set(ds.template[it,k])) for k in (0,1))
        seen[iv]+=1
        for part,y,dest in zip(chunks(h),ds.targets(),out):
            head=fit(part[it],y[it],len(it))
            dest[iv]=predict(part[iv],head)
    assert (seen==1).all()
    return out

def cv_choice(ds,cv,scores):
    # This rule is exploratory. The primary ordinary-dev analysis stays untouched.
    results={l:ds.summarize(ds.evaluate(scores_cv),ds.ix['train']) for l,scores_cv in cv.items()}
    pick=lambda key:min(results,key=lambda l:(-results[l][key],l))
    a,b=pick('chain_hits'),pick('end_hits')
    return a,b,[*scores[a][:2],scores[b][2]],results

def native_metrics(ds,ix,joint,native):
    old,new=ds.decode(joint),ds.decode(native)
    changed={k:mean(old[k][ix]!=new[k][ix]) for k in old}
    return {'affected_rows':len(ix),'changed_fraction_among_affected':changed,
            'scope':ds.summarize(ds.evaluate(native),ds.ix['scope']),
            'affected_before':ds.summarize(ds.evaluate(joint),ix),
            'affected_after':ds.summarize(ds.evaluate(native),ix)}

def arch(ds,name):
    start=time.perf_counter()
    m=json.loads((OUT/f'scope_{name}_features.json').read_text(encoding='utf8'))
    assert m['data_hash']==digest(ds.rows) and m['layers']==LAYERS[name]
    assert m['shape'][1:3]==[ds.n,4] and m['shape'][0]==len(m['layers'])
    score_by_layer={}
    native_by_layer={}
    cv_by_layer={}
    for j,l in enumerate(m['layers']):
        mem=np.load(CACHE/f'scope_{name}.npy',mmap_mode='r')
        assert list(mem.shape)==m['shape']
        raw,heads=fit_parts(ds,chunks(mem[j]))
        score_by_layer[l]=raw
        cv_by_layer[l]=template_cv(ds,mem[j])
        del mem
        if m.get('native_indices'):
            ix=np.array(m['native_indices'])
            assert np.isin(ix,ds.ix['scope']).all() and len(ix)==len(np.unique(ix))
            mem=np.load(CACHE/f'scope_{name}_native.npy',mmap_mode='r')
            assert mem.shape[1]==len(ix) and mem.shape[2:]==(4,m['shape'][-1])
            new=[x.copy() for x in raw]
            for arr,part,h in zip(new,chunks(mem[j]),heads):
                arr[ix]=predict(part,h)
            native_by_layer[l]=new
            del mem
        print(name,l,'fit',round(time.perf_counter()-start,2),flush=True)
    a,b,joint=selected(ds,score_by_layer)
    ca,cb,cj,validation=cv_choice(ds,cv_by_layer,score_by_layer)
    result={'chain_layer':a,'end_layer':b,'parameters_per_head':m['shape'][-1]+1,
            'layers':{str(l):ds.report(raw) for l,raw in score_by_layer.items()},
            'selected':ds.report(joint,True),
            'template_cv':{'chain_layer':ca,'end_layer':cb,'fold_predictions':validation,
                           'selected':ds.report(cj,True)}}
    print(name,'selected',a,b,short(result['selected']),flush=True)
    print(name,'template_cv',ca,cb,short(result['template_cv']['selected']),flush=True)
    if native_by_layer:
        native=[*native_by_layer[a][:2],native_by_layer[b][2]]
        result['native_sensitivity']=native_metrics(ds,ix,joint,native)
        result['native_sensitivity']['layers_scope']={
            str(l):ds.summarize(ds.evaluate(raw),ds.ix['scope']) for l,raw in native_by_layer.items()}
        cv_native=[*native_by_layer[ca][:2],native_by_layer[cb][2]]
        result['template_cv']['native_sensitivity']=native_metrics(ds,ix,cj,cv_native)
    result['elapsed_s']=round(time.perf_counter()-start,3)
    return result

def main():
    names=sys.argv[1:] or ['tiny','mac','dec']
    assert all(a in (*LAYERS,'baseline') for a in names)
    ds=Data()
    h=digest(ds.rows)
    v=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if FILE.exists() and 'baseline' not in names:
        result=json.loads(FILE.read_text(encoding='utf8'))
        if result['data_hash']!=h or result['program_hash']!=v:
            raise RuntimeError('Changed benchmark or script. Pass baseline and all requested models to rebuild.')
    else:
        result={'data_hash':h,'program_hash':v,'inventory':count_inventory(ds),
            'method':{'features':'train-only count vocabulary, L2 per vector except scalar baselines, train mean and RMS scale',
            'probe':'ridge alpha=1, no bias penalty, two BLAS threads, float64, threshold 1e-9',
            'supervision':'two independent shared polarity heads for four clauses plus parsed keys vs one final-answer head',
            'selection':'maximize dev chain for both structured heads; maximize dev end for direct head; then shallowest',
            'template_cv':'exploratory after ordinary-dev results. Train-only four folds by vote and ruling template id parity. Hold out a quadrant and fit on the opposite quadrant, so both template families are unseen. Maximize pooled held-out hits with same tie policy, refit on all train.',
            'scope':'binary formal semantics only; ranking presumes exactly one accepted source; no raw entity extraction',
            'name_mask':'char preceding 组 replaced with □ for the masked baseline; joins always use original keys',
            'answer':'independent signed vote of entity with highest ruling score, ties first; no assumed unique positive vote',
            'chain':'correct source and answer; strict_chain also requires both ruling signs correct',
            'graph':'all four polarity signs correct; parser supplies clause types, anchors, and entity links',
            'ranked':'additionally force a single positive vote by ranking the two votes, ties first',
            'pair':'both answers or both chains correct when one binary generator axis is toggled',
            'all16':'all 16 rows within a single (names, template pair) world correct. Shared templates prevent iid interpretation.',
            'native_sensitivity':'replace only affected test clause encodings, same trained heads and same dev layers'},
            'baseline':baseline(ds)}
    for name in names:
        if name!='baseline':
            result[name]=arch(ds,name)
        FILE.write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n',encoding='utf8')

if __name__=='__main__':main()
