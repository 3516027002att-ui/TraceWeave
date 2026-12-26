"""Verify rank lists and connected components. Compare unverified closure and exact checks separately."""
import sys, json
from collections import defaultdict, Counter
from statistics import fmean
from pathlib import Path
from itertools import combinations
from cue_verify import parse,digest,D,psutil
import reuse_job as job
EPS=1e-8
METHODS='h0 h12 text24 textAll para order token'.split()

def load(root):
    files=job.inputs()
    assert parse(D/'允许复用读前.json')['hash']==job.verify()
    r=parse(root/'run.json')
    o=parse(root/'output/receipt.json')
    assert (r['provider'],r['endpoint'],r['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert not r.get('aborted')and not r['exit'] and not r.get('issue')and not r['extra']
    assert not o.get('aborted')and not o['exit'] and o['unchanged'] and not o['extra']
    assert o['inputs']==r['inputs']=={k:digest(p)for k,p in files.items()}
    assert o['source']==r['outputs']['cue.py']==digest(root/'cue.py') and o['run']==digest(root/'run.json')
    assert o['output']==digest(root/'output/cues.json')
    data=parse(root/'output/cues.json')
    assert set(data)=={'all','clear'}
    if o['output']=='b154d3c07714b277ba81fe80efd15c0b337d7cfbb7d708dddda11f613354d930':
        # Preserve the rejected raw layout. Undo exactly one level of 2000-row chunking.
        for scope,last in [('all',1662),('clear',1631)]:
            chunks=data[scope]['edges']
            assert [len(g) for g in chunks]==[2000,2000,last]
            flat=[v for g in chunks for v in g]
            assert [flat[i:i+2000] for i in range(0,len(flat),2000)]==chunks
            data[scope]['edges']=flat
    return parse(files['old.json']),parse(files['sims.json']),data

def labels(nodes,edges):
    graph={i:set()for i in nodes}
    for i,j in edges:
        graph[i].add(j)
        graph[j].add(i)
    left=set(nodes)
    out=[-1]*637
    while left:
        root=min(left)
        left.remove(root)
        todo=[root]
        while todo:
            x=todo.pop()
            out[x]=root
            kids=graph[x]&left
            left-=kids
            todo.extend(kids)
    return out

def verify(old,sims,post,ids):
    assert set(post)=={'edges','components'}
    sites=[r[0]for r in sims['sites']]
    allowed={(i,j)for i,j in combinations(sorted(ids),2)if old[i]['doc']==old[j]['doc']and
        old[i]['p']!=old[j]['p'] and sites[i][-1]and sites[j][-1] and sites[i][0]==sites[j][0]}
    assert sorted(allowed)==[(i,j)for i,j,rows in post['edges']]
    assert len(post['components'])==len(METHODS)
    assert all(type(t) is int for i,j,row in post['edges'] for t in (i,j))
    assert all(type(t) is int for per in post['components'] for ids_ in per for t in ids_)
    vals={};adj=defaultdict(dict)
    for i,j,row,_ in sims['pairs']:
        if (i,j)not in allowed:continue
        vals[i,j]=adj[i][j]=adj[j][i]=row+[-abs(old[i]['p']-old[j]['p']),i-j,-abs(sites[i][1]-sites[j][1])]
    assert set(vals)==allowed
    report={}
    for m,name in enumerate(METHODS):
        ranks={}
        single=set()
        double=set()
        for i,j,row in post['edges']:
            assert len(row)==7
            ri,rj,flag=row[m]
            assert all(type(t) is int for t in (ri,rj,flag))
            val=vals[i,j][m]
            v=[sum(q[m]>=val-EPS for q in adj[t].values())for t in (i,j)]
            assert v==[ri,rj]
            expected=int(min(v)==1)+2*int(max(v)<=2)
            assert flag==expected
            if expected&1:single.add((i,j))
            if expected&2:double.add((i,j))
            ranks[i,j]=max(ri,rj)
        assert post['components'][m]==[labels(ids,single),labels(ids,double)]
        report[name]=ranks,single,double
    return allowed,report

def analyze(old,sims,nodes,edges,methods,scope):
    rows=parse(D/'自动选词复核.json')['rows']
    truth={(i,j)for i,j in edges if rows[i]['object']==rows[j]['object']}
    old_pair=parse(D/'同源配对复核.json')[scope]
    assert (len(truth),len(edges))==(old_pair['truth'],old_pair['edges'])
    assert truth=={tuple(row['pair']) for row in old_pair['details']}
    docs=sorted(set(v['doc']for v in old))
    def doc(i):return old[i]['doc']
    members=defaultdict(set)
    for i in sorted(nodes):
        if not sims['sites'][i][0][-1]:
            continue
        members[(doc(i),tuple(sims['sites'][i][0][0]),rows[i]['object'])].add(i)
    groups=[s for s in members.values()if len({rows[i]['p']for i in s})>1]
    assert {k for g in groups for k in combinations(sorted(g),2)if k in edges}==truth
    total=Counter(doc(i)for i,j in truth)
    def metric(selected):
        correct=selected&truth
        tp=len(correct);k=len(selected);g=len(truth)
        pos=Counter(doc(i)for i,j in selected)
        ok=Counter(doc(i)for i,j in correct)
        doc_f1=[2*ok[t]/(total[t]+pos[t])for t in docs if total[t]]
        return dict(n=k,tp=tp,fp=k-tp,fn=g-tp,p=tp/k if k else None,r=tp/g,
                    f1=2*tp/(g+k),macro=fmean(doc_f1),no_gold_false=sum(pos[t]for t in docs if not total[t]))
    def extend(selected):
        cc=labels(nodes,selected)
        parts=defaultdict(set)
        for i in sorted(nodes):parts[cc[i]].add(i)
        closure={(i,j)for i,j in edges if cc[i]==cc[j]}
        assert selected<=closure
        exact=[min(g)for g in groups if parts[cc[min(g)]]==g]
        false=Counter(cc[i]for i,j in closure-truth)
        error=max(false,key=lambda k:(false[k],-k))if false else None
        return dict(direct=metric(selected),closed=metric(closure),complete=len(exact),which=exact,
                    new_true=len((closure-selected)&truth),new_false=len(closure-truth-selected),
                    worst=sorted(parts[error])if error is not None else [],worst_false=false.get(error,0))
    def cutoff(g,ranks):
        # Prim, taking an unvisited vertex via the cheapest available edge.
        component={min(g)}
        ceiling=0
        while component!=g:
            choices=[(ranks[e],j)for i in component for j in g-component if (e:=(min(i,j),max(i,j)))in ranks]
            cost,b=min(choices)
            component.add(b)
            ceiling=max(ceiling,cost)
        return ceiling
    report={}
    for m,(ranks,single,double)in methods.items():
        assert {k for k,v in ranks.items()if v==1}==set(map(tuple,old_pair['methods'][m]['picks']))
        costs=[cutoff(g,ranks)for g in groups]
        caps={}
        for depth in [1,2,3,5,10,'all']:
            selected={e for e,v in ranks.items()if depth=='all' or v<=depth}
            raw=extend(selected&truth)
            cap=sum(1 for v in costs if depth=='all' or v<=depth)
            assert raw['complete']==cap and not raw['new_false']
            caps[str(depth)]=dict(checks=len(selected),tp=len(selected&truth),reachable=raw['closed']['tp'],complete=cap)
        assert caps['all']['reachable']==len(truth) and caps['all']['complete']==len(groups)
        report[m]=dict(single=extend(single),double=extend(double),verified=caps,thresholds=costs)
    return dict(nodes=len(nodes),groups=[sorted(g)for g in groups],truth=len(truth),possible=len(edges),
                real_docs=len(total),methods=report)
def main(folder):
    old,sims,post=load(folder)
    assert {i for i,r in enumerate(parse(D/'自动选词复核.json')['rows'])if r['risk']}=={477,478}
    out=dict(hashes={p.name:digest(p)for p in [Path(__file__),folder/'run.json',folder/'cue.py',folder/'output/receipt.json',
            folder/'output/cues.json',D/'允许复用读前.json',D/'允许复用收件.md',D/'同源配对复核.json']})
    for scope in ('all','clear'):
        nodes=set(range(637))-(set()if scope=='all'else {477,478})
        edges,methods=verify(old,sims,post[scope],nodes)
        out[scope]=analyze(old,sims,nodes,edges,methods,scope)
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('make','check') and sys.argv[2] in ('1','2')
    d=main(D/('允许复用程序'+sys.argv[2]))
    file=D/'允许复用复核.json'
    blob=(json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sys.argv[1]=='make':
        with file.open('xb')as f:f.write(blob)
    assert blob==file.read_bytes()
    print(digest(file),d['hashes'])
    q=d['clear']
    print(q['nodes'],q['possible'],q['truth'],len(q['groups']),q['real_docs'])
    for m,s in q['methods'].items():
        for name in ('single','double'):
            b=s[name]
            print(m,name,[[round(b[k][t],5)for t in ('tp','fp','f1','macro')]for k in ('direct','closed')],
                  b['complete'],b['worst_false'])
        print(m, [list(v.values())for v in s['verified'].values()])
    print('OK',psutil.Process().memory_info().peak_wset//2**20,'MiB')
