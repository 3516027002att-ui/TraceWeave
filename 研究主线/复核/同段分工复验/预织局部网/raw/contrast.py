"""Post-hoc audit of frozen raw observations. No prompt, model or prediction modification."""
from numeric_check import B,T,K,read,write,sha,pairs,LOCK,np,sys,math,json
from score import measure,E
from launch import base,docs
from tokenizers import Tokenizer
from collections import Counter
import re,csv,io,gc
def baseline(g,ref):
    words=[set(re.findall(r'\w+',x['quote'].lower()))for x in g['rows']]
    def row(i,j):
        L,R=words[i],words[j]
        a=len(L&R);d=i-j
        return dict(distance=-d,overlap=a/d,jaccard=a/len(L|R)/d,word=ref[i][j]/d,
                    brevity=1/(d*len(R)),sqrtword=ref[i][j]/math.sqrt(d),
                    distinct=a/math.sqrt(len(R)*d),short=1/len(R))
    grid=[[row(i,j)for j in range(i)]for i in range(len(words))]
    out={}
    for rule in grid[1][0]:
        mat=[[w[rule]for w in r]for r in grid]
        q=measure(mat,g)
        out[rule]=dict(single=q['first'],joint=q['both'],top_at_56=best(mat[56],3),
                         nearby_56={str(i):mat[56][i]for i in range(51,56)})
    return out
def best(row,k):
    idx=sorted(range(len(row)),key=lambda j:-row[j])
    return [j for j in idx[:k] if sum(v>=row[j]-E for v in row)<=k]
def hits(row,src):
    return all(sum(x>=row[j]-E for x in row)<=len(src)for j in src)
def scan(a,ix,target,sources):
    indices=ix[target]
    count=len(indices)
    prior=a[indices[0]-1,:target]
    block=a[indices,:target]
    avg=block.mean(0)
    before=hits(prior,sources);after=hits(avg,sources)
    pre=block.cumsum(0)/np.arange(1,count+1)[:,None]
    changes=[];prev=before
    for u,v in zip(indices,pre,strict=True):
        now=hits(v,sources)
        if now!=prev:changes.append([u,now])
        prev=now
    assert prev==after
    # Reading contribution from the given target, no intervention on the cached prefix.
    curves={}
    for src in sources:
        other=max((i for i in range(target)if i not in sources),key=lambda j:avg[j],default=None)
        if other is None:continue
        diff=block[:,src]-block[:,other]
        off=float(prior[src]-prior[other])
        assert abs(diff.mean()-(avg[src]-avg[other]))<1e-12
        curves[str(src)]={'competitor':other,'gap_before':off,'gap_after':float(diff.mean()),
                     'mean_change_from_before':float(diff.mean()-off),
                     'largest_positive':indices[int(diff.argmax())] if diff.max()>0 else None,
                     'largest_negative':indices[int(diff.argmin())] if diff.min()<0 else None}
    return dict(before=before,after=after,first=hits(block[0],sources),start=best(prior,len(sources)),
               final=best(avg,len(sources)),prefix_flips=changes,
               rows_at_target=sum(hits(r,sources)for r in block),n=count,gaps=curves)
def flat(text):
    return json.dumps(text,ensure_ascii=False)
def run():
    g=read(B/'private.json')
    org=docs()
    old=read(B/'comparison.json')['articles']
    stats={};controls={};totals=[]
    out=io.StringIO(newline='')
    tab=csv.writer(out,delimiter='\t',lineterminator='\n')
    tab.writerow(['text','model','block','span','token','start','end','literal','top_prediction','actual_p','actual_rank',
        'top1_now','top2_now','top1_cumulative','top2_cumulative']+['density_'+str(i)for i in [49,51,52,53,54,55,56,59]])
    for t,k,item,d,o in pairs():
        s=org[t]['text']
        if k==K[0]:controls[t]=baseline(g[t],d['scores']['word'])
        ix=item['used']
        tk=Tokenizer.from_file(str(base(k)/'tokenizer.json'));tk.no_padding();tk.no_truncation()
        full=tk.encode(s,add_special_tokens=False)
        assert full.ids==o['ids']and list(map(list,full.offsets))==o['offsets']
        # Only compare earlier rows that are provably recoverable without seeing any part of this target.
        excluded=[]
        for j in range(1,len(ix)):
            start=ix[j][0]
            cut=o['offsets'][start-1][1]
            ok=cut<=d['spans'][j][0] and tk.encode(s[:cut],add_special_tokens=False).ids==o['ids'][:start]
            if not ok:excluded.append(j)
        keys={name:v for fam in ['singles','joint']for name,v in g[t][fam].items()}
        assert not set(v[0]for v in keys.values()).intersection(excluded)
        result=stats[t+'/'+k]=dict(not_comparable=excluded,checked=len(ix)-1-len(excluded))
        for stage in ('12','end'):
            a=np.array(item[stage]['rows'])
            methods=old[t][k]['methods']['density'+stage]
            data={name:scan(a,ix,target,src)for name,(target,*src) in keys.items()}
            result[stage]=data
            for fam,ref in [('singles','first'),('joint','both')]:
                sub={name:data[name]for name in g[t][fam]}
                assert sorted(key for key,r in sub.items()if r['after'])==methods[ref]
                totals.append(dict(text=t,model=k,stage=stage,kind=fam,n=len(sub),
                   pre=sum(r['before']for r in sub.values()),first=sum(r['first']for r in sub.values()),
                   final=sum(r['after']for r in sub.values()),
                   gained=[key for key,r in sub.items()if r['after']and not r['before']],
                   lost=[key for key,r in sub.items()if not r['after']and r['before']]))
            # Trace ALL spans. Candidate IDs enter neither the softmax nor the averaging.
            for j in range(1,len(ix)):
                block=a[ix[j],:j];prefix=block.cumsum(0)/np.arange(1,len(block)+1)[:,None]
                for u,row,cum in zip(ix[j],block,prefix,strict=True):
                    l,h=o['offsets'][u]
                    def leaders(x):
                        order=np.argsort(-x,kind='stable')
                        return [int(order[i]) if len(order)>i and (i+1==len(order)or x[order[i]]>x[order[i+1]]+E)and (not i or x[order[i-1]]>x[order[i]]+E) else '' for i in (0,1)]
                    tab.writerow([t,k,stage,j,u,l,h,flat(s[l:h]),flat(tk.decode([o['best'][u-1]],skip_special_tokens=False)),
                                  math.exp(o['logp'][u-1]),o['rank'][u-1],*leaders(row),*leaders(cum)]+
                                 [row[i]if i<j else ''for i in [49,51,52,53,54,55,56,59]])
        del tk;gc.collect()
    return dict(lock=LOCK,file=sha(B/'contrast.py'),numerical=sha(B/'numeric_checked.json'),
                post_hoc=True,controls=controls,totals=totals,stats=stats),out.getvalue()
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['check'],['write'])
    a,v=run();out=B/'token_trace.tsv'
    if sys.argv[1]=='write':
        with out.open('x',encoding='utf-8-sig',newline='')as f:f.write(v)
    assert out.read_text(encoding='utf-8-sig')==v
    a['trace']=sha(out)
    if sys.argv[1]=='write':write(B/'contrast.json',a)
    assert read(B/'contrast.json')==a
    print('tokens per two stages',len(v.splitlines())-1)
    for q in a['totals']:
        if q['stage']=='12':print(*q.values())
    for t in T:
        print(t,[(m,len(a['controls'][t][m]['single']),a['controls'][t][m]['joint'])for m in a['controls'][t]])
    import psutil
    print('peak MiB',psutil.Process().memory_info().peak_wset/2**20)
