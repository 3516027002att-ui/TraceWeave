"""Score precomputed proposals, never used to produce a shortlist."""
from verify_scores import *
import gzip
P=B/'origins'
ways=['prose_first','table_first']
def stats(rows,keys=None):
    if not rows:return dict(papers=0,n=0)
    return summarize_rows(rows,list(rows[0][1])if keys is None else keys)
def cmp(rows,m1,m0):
    out=collections.defaultdict(list)
    for doi,row in rows:out[doi].append(int(row[m1])-int(row[m0]))
    delta={k:mean(out[k])for k in sorted(out)}
    d=np.array(list(delta.values()),dtype='f8');n=len(d)
    plus,minus=[int(np.sum(d*v>0))for v in (1,-1)]
    R=dict(by_doi=delta,win=plus,loss=minus,tie=n-plus-minus,n=n,diff=mean(delta.values())if n else None)
    if n>=5:
        a=plus+minus
        R['sign2']=min(1,2*sum(math.comb(a,j)for j in range(min(plus,minus)+1))/(2**a))
        r=np.random.default_rng(241224)
        samples=d[r.integers(0,n,(20000,n))].mean(axis=1)
        R['ci']=np.quantile(samples,[.025,.975]).tolist()
    return R
def top(xs,k):
    if not xs:return []
    mx=max(z[k]for z in xs)
    return [z for z in xs if mx-z[k]<=EPS]
def choose(xs):
    def one(q):return q[0][0]if len(q)==1 else None
    def order(x):
        r={}
        r['near']=one(top(x,0))
        for j,k in [(3,'a12'),(4,'end'),(5,'word')]:r[k]=one(top(x,j))
        ys=x
        for j in (6,7,5,0):ys=top(ys,j)
        r['strong']=one(ys)
        return r
    ys=top(xs,2)
    return dict(**order(xs),prob=one(ys),**{'p_'+k:i for k,i in order(ys).items()}),ys
def readstream(m,h,pin):
    path=P/m/(h+'.json.gz')
    assert pin[0]==sha(path) and pin[2]==sha(dest('new',m)/h/'read.json') and pin[3]==sha(obs('new',m)/h/'receipt.json')
    stream=json.loads(gzip.decompress(path.read_bytes()))
    assert stream['triples']==pin[1]
    return {(i,t):(prefix,entries)for i,t,prefix,entries in stream['rows']}
def score(m):
    lock=read(P/m/'done.json')
    assert lock['program']==sha(B/'origin_blind.py') and lock['plan']==[sha(B/k)for k in ['origin_plan.md','origin_detail.md','new/output_plan.md']]
    assert lock['readout']==sha(B/'frozen.json')
    data=read(result('new',m));ix=read(B/'new/researcher.json')
    assert set(lock['results'])=={v['hash']for v in data.values()}
    assert sha(result('new',m))==read(B/'new/results/manifest.json')['results'][m]
    pairs=[];sources={};seen=set();docs=set()
    for name,d in data.items():
        h=d['hash'];doi=d['doi'];meta=ix[name]
        for way in meta['directions']:
            assert (doi,way)not in docs;docs.add((doi,way))
        start=meta['selection']['bounds'][0]
        o=read(obs('new',m)/h/'output.json')
        V=read(dest('new',m)/h/'read.json')['spans']
        src=textfile('new',h).read_bytes().decode()
        cells=readstream(m,h,lock['results'][h])
        for i,u in enumerate(d['pairs']):
            way=u['way']
            assert way in meta['directions']
            identity=(doi,way,tuple(x[k][0]+start for x in u['edges']for k in ('src','dst')))
            assert identity not in seen;seen.add(identity)
            if u['reason']!='strict':continue
            a,j,b,k=u['indices'];p,w=u['pred'];t=p['t'];true,alt=p['ids']
            prefix,offers=cells[j,t]
            assert src[V[j][0]:o['offsets'][t][0]]==prefix
            assert p['ids']==w['ids'][::-1]and o['ids'][t]==true
            assert all(q[0]<j for q in offers)
            correct=next((z for z in offers if z[0]==a),None)
            other=next((z for z in offers if z[0]==b),None)
            by_id={z[1]:z[2]for z in offers}
            for target,score0 in zip(p['ids'],p['z']):
                if target in by_id:assert by_id[target]==score0
            pick,ys=choose(offers)
            prior=collections.Counter(src[l:r]for l,r,kind,c,d,_ in V if kind=='num'and d<V[j][3])
            reps=[prior[src[V[q][0]:V[q][1]]] for q in (j,k)]
            hit=correct is not None and correct[1]==true
            rival=other is not None and other[1]==alt
            has=any(z[0]==a for z in ys)
            valid=hit and has
            ranks=[x['ranks']for x in [u['split']['a12']]]
            f=pair_flags(u,'split')
            more=dict(first_output=p['delta']>EPS,first_best=p['ids'][0]==p['best'],
                first_a12=u['split']['a12']['diff'][0]>EPS,first_free=ranks[0][0]==1,
                joint=(f['both_best']and f['free_a12']and f['output']),
                free_and_output=f['output']and f['free_a12'],best_without_free=f['both_best']and not f['free_a12'],
                best_without_pair=f['both_best']and not f['a12'],first_order=u['same_order'],
                prior=u['prior']['a12']['hit'],end=u['end']['a12']['hit'],
                alt_ok=rival,source_ok=hit,distinct=len(by_id)>1,single_prints=reps==[1,1])
            row=dict(doc=name,pair=i,way=way,doi=doi,src=a,dst=j,opp=b,t=t,raw_counts=reps,nids=len(by_id),
                     metrics=dict(**f,**more))
            pairs.append(row)
            key=(doi,way,start+V[j][0],start+o['offsets'][t][0],start+V[a][0])
            marks=dict(available=hit,in_best=has,valid=valid,global_top=true==p['best'],
                       many=len(offers)>1,distinct=len(by_id)>1,empty=not offers,single=len(offers)==1,
                       multi_best=len(ys)>1,collision=len(ys)>1 and len(by_id)>1,
                       ambiguous=valid and len(ys)>1 and len(by_id)>1,once=reps[0]==1)
            marks.update({q:v==a for q,v in pick.items()})
            # When the source uses a different native continuation, a high address score
            # alone can be correct. Separate that case in the coverage flags.
            for label in ['p_a12','p_end','p_word','p_near']:
                marks[label+'_gain']=marks[label]and not marks['p_strong']
                marks[label+'_loss']=marks['p_strong']and not marks[label]
            z=dict(doc=name,doi=doi,way=way,src=a,dst=j,t=t,actual=true,prefix=prefix,n=len(offers),nids=len(by_id),nmax=len(ys),
                   source_id=None if not correct else correct[1],max_ids=sorted(set(y[1]for y in ys)),best=[v[0]for v in ys],picked=pick,metrics=marks)
            if key in sources:assert sources[key]==z
            sources[key]=z
    by={}
    for way in ways:
        G=by[way]=dict(pairs={},sources={})
        pool=[r for r in pairs if r['way']==way];addresses=[r for r in sources.values()if r['way']==way]
        for key,sub in [('all',pool),('aligned',[v for v in pool if v['metrics']['order']]),
                        ('reverse',[v for v in pool if not v['metrics']['order']]),
                        ('unique',[v for v in pool if v['metrics']['single_prints']and v['metrics']['distinct']and v['metrics']['source_ok']and v['metrics']['alt_ok']]),
                        ('reverse_unique',[v for v in pool if not v['metrics']['order']and v['metrics']['single_prints']and v['metrics']['source_ok']and v['metrics']['alt_ok']])]:
            rows=[(v['doi'],v['metrics'])for v in sub]
            t=G['pairs'][key]=stats(rows)
            t['vs_order']=cmp(rows,'output','order')
            t['vs_first']=cmp(rows,'first_output','first_order')
            t['options']=dict(collections.Counter(str(v['nids'])for v in sub))
        for key in ['all','available','many','distinct','valid','collision','ambiguous','once_ambiguous','once_distinct','unique_candidate','empty','wrong_or_missing']:
            def keep(f):
                if key in f:return f[key]
                if key=='all':return True
                if key=='unique_candidate':return f['single']
                if key=='wrong_or_missing':return not f['available']
                if key.startswith('once_'):return f['once']and f[key[5:]]
                raise ValueError(key)
            rows=[(v['doi'],v['metrics'])for v in addresses if keep(v['metrics'])]
            t=G['sources'][key]=stats(rows)
            for j in ('p_a12','p_end'):
                t[j+'_vs_text']=cmp(rows,j,'p_strong')
        t=G['pairs']['all']
        original=read(B/'new/results/summary.json')[m][way]['strict_split']
        assert t['papers']==original['papers']and t['n']==original['n']
        if t['n']:
            assert all(t['macro'][k]==v for k,v in original['macro'].items())
            assert sum(t['options'].values())==t['n']
        print(m,way,'pairs',t['papers'],t['n'],'addresses / ambiguous',G['sources']['all']['n'],G['sources']['ambiguous']['n'])
    return dict(source=sha(Path(__file__)),proposals=sha(P/m/'done.json'),primary=sha(result('new',m)),checked_pairs=len(seen),stats=by,pairs=pairs,sources=list(sources.values()))
def main(write):
    check_locked()
    summary={}
    for m in K:
        w=P/(m+'.json')
        r=score(m)
        if write:put(w,r)
        assert read(w)==r
        summary[m]=dict(results=sha(w),stats=r['stats'])
    path=P/'summary.json'
    if write:put(path,summary)
    assert read(path)==summary
    print(sha(path))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    main(sys.argv[1]=='write')
