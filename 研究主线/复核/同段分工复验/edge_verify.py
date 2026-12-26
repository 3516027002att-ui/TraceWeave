"""Validate unsupervised proposals, then compare to fixed addresses. No inference."""
from pathlib import Path
from itertools import combinations
from statistics import fmean
from collections import Counter,defaultdict
import sys,json
from cue_verify import parse,digest,D,psutil
import edge_job as job
TOL=1e-8
METHODS='h0 h12 text24 textAll para order token'.split()

def load(d):
    assert parse(D/'同源配对读前.json')['hash']==job.verify()
    assert digest(D/'同源配对收件.md')=='5c680a21cdcc6447979d51309bc469487af3829bb1b3882e1412e57155107c75'
    rec=parse(d/'output/receipt.json')
    run=parse(d/'run.json')
    assert run['endpoint']=='https://opencode.ai/inference/go/v1'and run['model']=='deepseek-v4.1-flash'
    assert run['outputs']['cue.py']==rec['source']==digest(d/'cue.py')
    assert digest(d/'run.json')==rec['run']
    assert rec['unchanged']and not rec['extra'] and not rec['exit']and not rec.get('aborted')
    assert rec['output']==digest(d/'output/cues.json')
    paths=job.inputs()
    assert {k:digest(p)for k,p in paths.items()}==rec['inputs']==run['inputs']
    return parse(paths['old.json']),parse(paths['sims.json']),parse(d/'output/cues.json')

def validate(items,src,posted):
    info=[r[0] for r in src['sites']]
    assert set(posted)=={'neighbors','blocks','mutual'}
    n=len(items)
    assert len(info)==len(posted['neighbors'])==n==637
    field=[(x['doc'],tuple(q[0]))for x,q in zip(items,info,strict=True)]
    C=defaultdict(list)
    for i,x in enumerate(field):
        if info[i][-1]:C[x].append(i)
    full={(i,j)for v in C.values()for i,j in combinations(v,2)if items[i]['p']!=items[j]['p']}
    scores={}
    adj=[{}for i in items]
    for i,j,sim,_ in src['pairs']:
        if (i,j) not in full:continue
        assert sim and (i,j) not in scores
        a=sim+[-abs(items[i]['p']-items[j]['p']),i-j,-abs(info[i][1]-info[j][1])]
        scores[i,j]=adj[i][j]=adj[j][i]=a
    assert set(scores)==full
    for i,nb in enumerate(posted['neighbors']):
        assert len(nb)==len(METHODS)
        for m,order in enumerate(nb):
            assert sorted(order)==sorted(adj[i])
            assert all((adj[i][a][m],-a)>(adj[i][b][m],-b)for a,b in zip(order,order[1:]))
    assert [(i,j)for i,j,q in posted['blocks']]==sorted(scores)
    for i,j,q in posted['blocks']:
        assert len(q)==len(METHODS)
        for m,lists in enumerate(q):
            assert len(lists)==2
            for a,b,ids in [(i,j,lists[0]),(j,i,lists[1])]:
                assert ids==sorted(z for z,v in adj[a].items()if z!=b and v[m]>=scores[i,j][m]-TOL)
    return field,adj,scores

def matching_limit(nodes,items):
    per=Counter(items[i]['p']for i in nodes)
    n=len(nodes)
    limit=min(n//2,n-max(per.values()))
    found=0
    while len(per)>1:
        for k,v in per.most_common(2):
            if v==1:del per[k]
            else:per[k]-=1
        found+=1
    assert found==limit
    return found

def calc(items,field,adj,scores,posted,tags,clear,triples):
    keep={i for i,r in enumerate(tags)if not clear or not r['risk']}
    docs=sorted(set(items[i]['doc']for i in keep))
    gold=[r['gold']for r in tags]
    edges={(i,j)for i,j in scores if i in keep and j in keep}
    truth={k for k in edges if gold[k[0]]==gold[k[1]]}
    positions=defaultdict(list)
    for i in sorted(keep):positions[field[i],gold[i]].append(i)
    cap=sum(matching_limit(v,items)for v in positions.values())
    selected=[]
    for m,method in enumerate(METHODS):
        chosen={}
        for i in keep:
            available=[j for j in posted['neighbors'][i][m] if j in keep]
            if not available:continue
            if len(available)==1 or adj[i][available[1]][m]<adj[i][available[0]][m]-TOL:
                chosen[i]=available[0]
        links={(i,j) for i,j in chosen.items() if i<j and chosen.get(j)==i}
        filtered={(i,j)for i,j in posted['mutual'][m]if i in keep and j in keep}
        assert filtered<=links and (clear or links==filtered)
        checked={(i,j)for i,j,r in posted['blocks'] if (i,j)in edges and
                 all(not (keep&set(v))for v in r[m])}
        assert checked==links and len(links&truth)<=cap
        selected.append(links)
    degree=Counter(i for pair in truth for i in pair)
    def metric(candidates,correct):
        tp=len(candidates&correct)
        n=len(candidates);g=len(correct)
        return dict(proposed=n,true=tp,false=n-tp,missed=g-tp,covered=2*n,
                    correct_endpoints=2*tp,precision=tp/n if n else None,recall=tp/g if g else None,
                    f1=2*tp/(n+g)if g+n else None)
    report={}
    for m,method in enumerate(METHODS):
        links=selected[m]
        fixed={tuple(v)for v in posted['mutual'][m] if tuple(v)in edges}
        def restrict(pairs,doc):return {k for k in pairs if items[k[0]]['doc']==doc}
        per={d:metric(restrict(links,d),restrict(truth,d))for d in docs}
        bar=[v['f1']for v in per.values() if v['recall'] is not None]
        others=set().union(*(a for j,a in enumerate(selected)if m!=j))
        report[method]=dict(totals=metric(links,truth),docs=len(bar),macro=fmean(bar),
                            no_truth_false=sum(w['false']for w in per.values()if w['recall'] is None),
                            fixed=metric(fixed,truth),per_doc=per,unique_good=sorted((links&truth)-others),
                            unique_bad=sorted(links-truth-others),picks=sorted(links))
    # The simultaneous three-position test must agree with fixed third-position scores.
    by_pair=[]
    seen={}
    for i,j in sorted(truth):
        third=sorted(k for k in adj[i].keys()&adj[j].keys()&keep if gold[k]!=gold[i])
        assert all(k not in (i,j) for k in third)
        witness={}
        for m,method in enumerate(METHODS):
            blocked=sorted({k for a,b in ((i,j),(j,i))for k in adj[a] if k in keep and k!=b
                           and adj[a][k][m]>=adj[a][b][m]-TOL})
            failures=sorted(set(third)&set(blocked))
            label=('empty' if not third else 'always' if not failures else
                   'never' if len(failures)==len(third)else 'mixed')
            inside=(i,j)in selected[m]
            assert inside==(not blocked)
            if inside:assert not failures
            witness[method]=dict(label=label,failed=failures,blocked=blocked,mutual=inside)
        for k in third:
            key=tuple(sorted((i,j,k)))
            assert key not in seen
            seen[key]=[k not in witness[m]['failed']for m in METHODS]
        by_pair.append(dict(pair=[i,j],doc=items[i]['doc'],col=gold[i],third=third,results=witness))
    if clear:assert seen==triples
    for m in METHODS:
        labels=Counter()
        for r in by_pair:
            y=r['results'][m]
            labels[y['label']]+=1
            labels['wins']+=len(r['third'])-len(y['failed'])
            if y['label']=='always' and not y['mutual']:
                labels['always_missed']+=1
                if any(gold[k]==r['col']for k in y['blocked']):labels['same_source_block']+=1
                if any(gold[k]!=r['col']for k in y['blocked']):labels['same_paragraph_block']+=1
            if y['mutual'] and y['label']=='empty':labels['empty_picked']+=1
        report[m]['labels']=dict(labels)
    return dict(nodes=len(keep),edges=len(edges),truth=len(truth),active=len(degree),
                ceiling=cap,triplets=len(seen),methods=report,details=by_pair)
def main(d):
    items,src,post=load(d)
    field,adj,scores=validate(items,src,post)
    refs=parse(D/'自动选词复核.json')['rows']
    keys=parse(D/'answers.json')
    assert digest(D/'answers.json')==parse(D/'材料封存.json')['files']['answers.json']
    cnt=Counter()
    for r,x in zip(refs,items,strict=True):
        doc=r['doc']; k=keys[doc]['slots'][cnt[doc]]
        cnt[doc]+=1
        assert (doc,r['p'],r['m'])==(x['doc'],x['p'],x['m'])
        assert (r['gold'],r['risk'],r['p'])==(k['j'],k['risk'],k['p'])
    tri=parse(D/'三处同源复核.json')
    assert tri['methods']==METHODS
    checks={tuple(t['ids']):[v==(1<<['aab','aba','abb'].index(t['shape']))for v in t['best']]
            for t in tri['trials']if t['across'] and t['reader']=='mark'}
    assert len(checks)==6357
    out=dict(hashes={p.name:digest(p)for p in [Path(__file__),d/'run.json',d/'cue.py',d/'output/receipt.json',
                 d/'output/cues.json',D/'同源配对读前.json',D/'同源配对收件.md',D/'三处同源复核.json']})
    for key in ['clear','all']:
        out[key]=calc(items,field,adj,scores,post,refs,key=='clear',checks)
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('make','check') and sys.argv[2]in ('1','2')
    data=main(D/('同源配对程序'+sys.argv[2]))
    out=D/'同源配对复核.json'
    blob=(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sys.argv[1]=='make':
        with out.open('xb')as stream:stream.write(blob)
    assert blob==out.read_bytes()
    print(digest(out),data['hashes'])
    for scope in ('clear','all'):
        r=data[scope]
        print(scope,{k:v for k,v in r.items()if k not in ('details','methods')})
        for name,b in r['methods'].items():
            print(name,b['totals']['proposed'],b['totals']['true'],b['docs'],round(b['macro'],6),
                  b['no_truth_false'],len(b['unique_good']),b['labels'],b['totals']==b['fixed'])
    print('OK',psutil.Process().memory_info().peak_wset//2**20)
