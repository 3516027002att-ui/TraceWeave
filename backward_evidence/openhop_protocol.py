"""Protocol for fixed-budget and marginal-coverage HotpotQA retrieval."""
from openhop_fit import *
from openhop_wire import Full,greedy,read,question,record,native,fulltext,lazy,direct
from seam_core import SHA,tokenizer
from openhop_source import REV
import tokenizers,pyarrow,random,math,statistics
import openhop_linear as linear
METHODS=['bm25','heuristic','lin21','lin29','tiny','skim','local','undirected','directed','pair0','pairlink','pairperm','only0','onlylink','onlyperm','docpair','skimperm']
BUDGETS=[128,192,256,384]
ALPHAS=[10,5]
CONF=['skim','directed']
FILES=['openhop_source.py','openhop_rank.py','openhop_light.py','openhop_fit.py','openhop_design.json',
       'openhop_protocol.py','openhop_wire.py','openhop_check.py','openhop_time.py','seam_core.py','evidence_units.py','probe.py','natural_ref.py','openhop_linear.py','openhop_linear.json']
SEED=773969
def spec():
    dev=json.loads((BASE/'openhop_design.json').read_bytes())
    for name,v in dev['scripts'].items():assert sha((BASE/name).read_bytes())==v
    assert gb.__version__==dev['versions']['lgb'] and DIGEST==dev['source']
    for m,h in dev['models'].items():assert sha(model_path(m).read_bytes())==h['sha']
    return dict(methods=METHODS,base_models=MODELS,conf_models=CONF,alphas_pct=ALPHAS,seed=SEED,
                budgets=BUDGETS,byte_multiplier=4,source=DIGEST,revision=REV,
                hash_files={f:sha((BASE/f).read_bytes()) for f in FILES},tokenizer=SHA,
                version=[tokenizers.__version__,gb.__version__,np.__version__,pyarrow.__version__],
                scope='HotpotQA distractor public validation only. SHA-256 threshold buckets by question ID, fixed before inspection. Design used to fit trees. Cal only for order statistics. Audit only final diagnostic. Not an official held-out test. Repeated titles and passages possible. No new human rating.',
                input='Raw question and ordered candidate titles and sentences as published. No ID, answer, type, level, labels, corpus statistics, or global title lexicon supplied to rankers. Positions are candidate document and sentence ordinals. No generation.',
                hypothesis='Primary endpoint is full inclusion of annotated (title, sentence ordinal) facts under a packet limit of 256 native IDs AND 1024 UTF-8 bytes including the question. Paired differences skim vs tiny, directed vs local, directed vs undirected. Other measurements descriptive. No assumption directed beats symmetric.',
                fallback='No silent omissions. Missing/out-of-range annotation or duplicate keys count as uncovered in every method. If the question alone exceeds budget, no packet is issued. No hard cap on the calibrated sets. Context and answers checked separately.',
                wire='Packet carries question and one line per evidence sentence with both indices and title; UTF8 quote backslash, newline, carriage return and tab. Compare native whole-packet encoding and inverse mapping. Do not claim that an ID-only decoder restores non-NFC bytes. Also count unsegmented whole paragraphs including question and one title per paragraph.',
                methods_note='BM25 across sentences with prefixed title. Heuristic ranks a document pair by lexical scores plus a title link. Tiny/skim use 21/29 features. Local vs undirected vs directed 72/106/106. Undirected symmetrizes document links only, retaining the source sentence features. Pair0 and pairlink are adaptations of a static-pair control with directed model logits standardized per question, first candidate top 12, second any different normalized title, optional 0.4 link in either direction, both must fit. Heuristic and links use normalized titles stripped of trailing parentheses, other normalizations differ from published baselines. All greedily fill remaining slots in rank order, skipping too-long rows.',
                conf='Calibrate three nested families on cal. Scores are maximum gold rank, maximum 1-p, and maximum 1-p/(1+row_bytes/160) respectively. k=ceil((n+1)*(1-alpha)); ties included. Comparison uses marginal complete supporting fact coverage; validity conditional on exchangeable questions and frozen pipeline. Missing labels are a retrieval failure. No joint or conditional guarantee.',
                cost='Fixed-budget skim lazy and eager must match in picked IDs, bytes and positions. Primary audit compares every floor bound and every selected packet to native whole encoding. Also compare direct calibrated pack to pretokenize-all. Results contain operation counts as well as fully priced selected sets. Timing on first 128 audit cases shuffled 7 repeats single worker after warmup. No disk/metric/training cost.',
                extra='Secondary baselines. L2 logistic regression on standardized 21 or 29 lexical features and a separate 38-dimensional logistic document-pair classifier trained only on design. Docpair restricts skim to its two docs. Pairperm shuffles mention targets within the non-self candidates per source with fixed seed, no text or position changes. Only0, onlylink and onlyperm enforce the seed pair for all rows (empty seed falls back to unrestricted). Skimperm perturbs the 29-feature model at inference only. Paired sensitivity for skim vs heuristic, lin29 vs lin21, skim vs skimperm, directed vs skim, pairlink vs pair0, onlylink vs only0, onlylink vs onlyperm, only0 vs directed, docpair vs skim. Gold-title connected components within audit. Standard errors are descriptive.',
                stats='Wilson 95% per method for descriptive rates, percentile paired bootstrap 3000 draws by question for contrasts. No family-wise testing. Repeated titles and related questions violate independence; also report a no-gold-title-overlap subset and perform title-connected cluster sensitivity. No semantic equivalence claim.')
LOCK=BASE/'openhop_lock.json'
def frozen():
    ex=spec()
    assert json.loads(LOCK.read_bytes())==ex
    return sha(LOCK.read_bytes())
def predictors():
    return {m:gb.Booster(model_file=str(model_path(m))) for m in MODELS}
def score(mdl,mat):
    return mdl.predict(mat,num_threads=1).tolist()
def rankings(q,c,models):
    v=science(q,c);g=network(v)
    out={m:score(models[m],light(c,q,m=='skim') if m in ('tiny','skim') else matrix(v,g,m)) for m in MODELS}
    out['bm25']=v['tbm']
    out['heuristic']=heuristic(v,g)
    return out,v,g
def permute(c,loc,mentions):
    rng=random.Random(SEED)
    n=len(c['title'])
    dest=[set() for _ in range(n)]
    src=[set() for _ in range(n)]
    maps=[]
    for i in range(n):
        others=[t for t in range(n) if i!=t]
        buf=list(others)
        rng.shuffle(buf)
        maps.append(dict(zip(others,buf)))
    changed=[]
    for (i,j),targets in zip(loc,mentions):
        new={maps[i][t] for t in targets}
        changed.append(new)
        for t in new:
            dest[t].add(i)
            src[i].add(t)
    return dest,src,changed
def allranks(q,c,models,lm):
    from openhop_light import index,features
    out,v,g=rankings(q,c,models)
    extra,pair=linear.pred(q,c,lm)
    out.update(extra)
    ix=index(c)
    alt=ix[:6]+permute(c,ix[2],ix[-1])
    out['skimperm']=score(models['skim'],features(alt,q))
    return {n:order(o) for n,o in out.items()},out,v,g,pair,permute(c,v['loc'],g[2])[2]
def static(W,v,g,rank,prob,limit,perm):
    # Simultaneous two weights, O(12 n). No ground truth is accessed.
    val=np.asarray(prob)
    logit=np.log(val/(1-val))
    z=(logit-np.mean(logit))/(np.std(logit) or 1)
    best=[-math.inf]*3; chosen=[()]*3
    maxid,maxbytes=limit
    a,b=W.costs([])
    for k in rank[:12]:
        i=W.loc[k][0]
        for s in rank:
            j=W.loc[s][0]
            if i==j or v['forms'][i]==v['forms'][j]:continue
            if a+W.ids[k]+W.ids[s]>maxid or b+W.bytes[k]+W.bytes[s]>maxbytes:continue
            link=(j in g[2][k]) or (i in g[2][s])
            alt=(j in perm[k]) or (i in perm[s])
            for l,r in enumerate((z[k]+z[s],z[k]+z[s]+.4*int(link),z[k]+z[s]+.4*int(alt))):
                if r>best[l]:
                    best[l]=r;chosen[l]=(k,s)
    result=[greedy(W,rank,limit,freeze=p) for p in chosen]
    for p in chosen:
        docs={W.loc[k][0] for k in p}
        result.append(greedy(W,[k for k in rank if not p or W.loc[k][0] in docs],limit,freeze=p))
    return result
def fixed(W,pack,b):
    orders,out,v,g,pair,perm=pack
    cap=(b,4*b)
    result={m:greedy(W,r,cap) for m,r in orders.items()}
    result.update(zip(['pair0','pairlink','pairperm','only0','onlylink','onlyperm'],static(W,v,g,orders['directed'],out['directed'],cap,perm)))
    result['docpair']=greedy(W,[k for k in orders['skim'] if W.loc[k][0] in pair],cap)
    assert set(result)==set(METHODS)
    return result
def nonconform(q,c,ps):
    loc=locations(c)
    a=[0]*len(ps)
    for j,k in enumerate(order(ps)):a[k]=j+1
    return dict(rank=a,prob=[1-p for p in ps],bytes=[1-p/(1+len(record(c,*loc[i]).encode())/160.) for i,p in enumerate(ps)])
def selected(r,sc,th):
    return tuple(k for k in r if sc[k]<=th)
def fitquant(vals):
    n=len(vals);out={}
    for alpha in ALPHAS:
        k=((100-alpha)*(n+1)+99)//100
        out[str(alpha)]=dict(k=k,n=n,threshold=sorted(vals)[k-1] if k<=n else 1e9)
    return out
def calibrate():
    lock=frozen()
    m=predictors()
    scores={b:{} for b in CONF}
    seen=set();nfail=0
    for d in examples('cal'):
        assert d['id'] not in seen
        seen.add(d['id'])
        q,c=d['question'],d['context']
        hit,ok=target(d,locations(c))
        nfail+=int(not ok)
        v=science(q,c)
        for name in CONF:
            mat=light(c,q) if name=='skim' else matrix(v,network(v),name)
            ps=score(m[name],mat)
            for kind,A in nonconform(q,c,ps).items():
                val=max(A[k] for k in hit) if ok else 1e9
                scores[name].setdefault(kind,[]).append(val)
    z={name:{t:fitquant(r) for t,r in methods.items()} for name,methods in scores.items()}
    path=BASE/'openhop_cal.json'
    data=dict(sha=lock,unique=len(seen),invalid=nfail,thresholds=z)
    if path.exists():assert data==json.loads(path.read_bytes())
    else:save('openhop_cal.json',data)
    print('cal',lock,len(seen),nfail,z,flush=True)
def main():
    assert __debug__
    stage=sys.argv[1]
    if stage=='freeze':
        assert not LOCK.exists() and not (BASE/'openhop_cal.json').exists() and not (BASE/'openhop_audit.json').exists()
        save('openhop_lock.json',spec())
        print(frozen())
    elif stage=='cal':calibrate()
    else:raise ValueError(stage)
if __name__=='__main__':main()
