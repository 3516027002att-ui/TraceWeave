"""Read-only review of frozen ProofWriter experiments. No network, no neural weights.
Run with python -B timeline_review.py --save to write a separate audit record.
The default compares the deterministic record with the saved JSON, if present.
"""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import file_digest, sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
import re
from statistics import median
from struct import pack

from proofext_fetch import CACHE
from integrated_check import replay as legacy
from integrated_logic import project, solve as candidate, spans
from temporal_logic import graph, solve as temporal_candidate
from proofext_logic import parse_theory
from probe import DEFAULT

BASE = Path(__file__).resolve().parent
OUT = BASE/'timeline_review.json'
VARS = {'someone','something'}

def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()

def read(name):
    return json.loads((BASE/(name+'.json')).read_bytes())

def check_files(expected):
    for name,h in expected.items():
        assert digest(BASE/name)==h, name

def literals(rep):
    rows = re.findall(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)',rep)
    assert rows and 4*len(rows)==len(re.findall(r'"[^"]+"',rep))
    return tuple((a,b,c,'+' if sign=='+' else '-') for a,b,c,sign in rows)

def flip(a):
    return a[:3]+('+' if a[3]=='-' else '-',)

def compile_official(doc):
    # Do not call a text parser to construct the reference graph.
    src = [*doc['triples'].values(), *doc['rules'].values()]
    assert ' '.join(x['text'] for x in src)==doc['theory']
    templates = [literals(x['representation']) for x in src]
    domain = {a for row in templates for a,b,c,s in row if a not in VARS}
    domain |= {c for row in templates for a,b,c,s in row if b!='is'}
    groups = []
    for row in templates:
        names = {a for a,_,_,_ in row if a in VARS}
        assert len(names)<=1
        assert row[-1][0] not in VARS or row[-1][0] in {x[0] for x in row[:-1]}
        group = set()
        for name in sorted(domain) if names else [None]:
            instance = tuple((name if a in VARS else a,b,c,s) for a,b,c,s in row)
            group.add((instance[-1],instance[:-1]))
        groups.append(group)
    return groups

def strict(z, root, deadline, groups, first):
    # The submitted graph has to be a unique, reachable DAG with valid
    # official rule instances. Check cycles by bottom-up leaf removal.
    when, dag = z
    assert when==first and 1<=when<=deadline<=len(groups)
    nodes = {a:(k,body) for a,k,body in dag}
    assert root in nodes and len(nodes)==len(dag)
    assert max(k for k,_ in nodes.values())==first
    seen = set()
    todo = [root]
    while todo:
        a = todo.pop()
        if a in seen:
            continue
        seen.add(a)
        assert a in nodes
        k, body = nodes[a]
        assert type(k) is int and 1<=k<=when
        assert (a,body) in groups[k-1] or (a,body[::-1]) in groups[k-1]
        todo.extend(body)
    assert len(seen)==len(nodes)
    done = set()
    while len(done)<len(nodes):
        nxt = {a for a,(_,body) in nodes.items() if set(body)<=done}
        assert len(nxt)>len(done), 'unsupported cycle'
        done = nxt
    return {k for k,_ in nodes.values()}

def challenges():
    a,b,c = [(x,'is','red','+') for x in ('Anne','Bill','Carol')]
    g = [
        ('self',((a,a),), (1,((a,1,(a,)),)), 1, 1),
        ('cycle',((b,a),(a,b)),(2,((a,1,(b,)),(b,2,(a,)))),2,2),
        ('duplicate_overwrites_cycle',((a,a),(a,)),(2,((a,1,(a,)),(a,2,()))),2,2),
        ('zero_wraps_to_future',((b,a),(b,)),(1,((a,1,(b,)),(b,0,()))),1,1),
        ('unreachable',((a,),(b,)), (2,((a,1,()),(b,2,()))),2,2),
        ('too_late',((a,),(a,)),(2,((a,2,()),)),2,1),
        ('unavailable',((b,),(b,a)), (2,((a,2,(b,)),(b,1,()))),1,2),
        ('wrong_premise',((b,),(c,a)), (2,((a,2,(b,)),(b,1,()))),2,2),
        ('valid',((b,),(b,a)),(2,((a,2,(b,)),(b,1,()))),2,2),
        ('valid_same_step',((b,a),(b,)),(2,((a,1,(b,)),(b,2,()))),2,2),
        ('valid_repeat',((b,),(b,b,a)),(2,((a,2,(b,b)),(b,1,()))),2,2),
        ('valid_diamond',((b,),(b,c),(b,c,a)),(3,((a,3,(b,c)),(c,2,(b,)),(b,1,()))),3,3),
    ]
    def accepted(fn,*args):
        try:
            fn(*args)
        except (AssertionError, KeyError, IndexError):
            return False
        return True
    out = {}
    for name,meta,z,t,first in g:
        groups = [{(r[-1],r[:-1])} for r in meta]
        ok = accepted(strict,z,a,t,groups,first)
        old = accepted(legacy,z,a,t,meta)
        assert ok==name.startswith('valid')
        if name in ('self','cycle'):
            assert not old
        out[name] = dict(legacy_accepts=old,strict_accepts=ok)
    # The least fixed point itself must not bootstrap a self-supporting SCC.
    case = 'If Anne is red then Anne is blue. If Anne is blue then Anne is red. Anne is red.'
    rows = project(case,spans(case),None,False)
    for level in ('answer','proof','history'):
        out1 = candidate(rows,[(1,a),(2,a),(3,a)],level)
        assert out1[:2]==[(((),()),())]*2 and out1[2][0][0]
    return out

def compile_int(groups):
    ids = {}
    def idx(a):
        return ids.setdefault(a,len(ids))
    edges = []
    for i,group in enumerate(groups,1):
        for a,body in sorted(group):
            assert len(body)<=2
            x,y = ([idx(b) for b in body]+[-1,-1])[:2]
            edges.append((i,idx(a),x,y))
    return ids,edges

def arrival(edges,n,m,omit1=0,omit2=0):
    # Global relaxation on min(max(source, premise arrivals)), starting
    # from no evidence. No time logs, support enumeration or cut algebra.
    times = [n+1]*m+[0]  # -1 is the empty body with time 0
    changed = True
    while changed:
        changed = False
        for i,a,x,y in edges:
            if i==omit1 or i==omit2 or i>=times[a]:
                continue
            t = times[x]
            if times[y]>t:
                t = times[y]
            if i>t:
                t = i
            if t<times[a]:
                times[a] = t
                changed = True
    return times

def all_histories(groups):
    n = len(groups)
    ids,edges = compile_int(groups)
    m = len(ids)
    f = arrival(edges,n,m)
    known = {a:j for a,j in ids.items() if f[j]<=n}
    one = [f]+[arrival(edges,n,m,i) for i in range(1,n+1)]
    single = {j:tuple((i,one[i][j]) for i in range(1,n+1) if one[i][j]>f[j]) for j in known.values()}
    pair = {j:[] for j in known.values()}
    for i,k in combinations(range(1,n+1),2):
        two = arrival(edges,n,m,i,k)
        for j in known.values():
            start = max(one[i][j],one[k][j])
            if start<two[j]:
                assert start>=k and start>=f[j]
                pair[j].append((i,k,start,two[j]))
    return {a:(f[j],single[j],tuple(pair[j])) for a,j in known.items()}

def cap(h,t):
    if not h or h[0]>t:
        return ()
    first,s,p = h
    return (first, tuple((i,min(v,t+1)) for i,v in s),
            tuple((i,k,x,min(y,t+1)) for i,k,x,y in p if x<=t))

def sent(z):
    ids = {i for i,_ in z[1]}
    for i,k,_,_ in z[2]:
        ids.update((i,k))
    return ids

def wire(tk,text):
    # Build the independent serialization directly from one whole text.
    cuts = [i+1 for i,ch in enumerate(text) if ch=='.']
    records = [[] for _ in cuts]
    enc = tk.encode(text,add_special_tokens=False)
    k = 0
    for v,(a,b) in zip(enc.ids,enc.offsets):
        while a>=cuts[k]:
            k += 1
        assert (cuts[k-1] if k else 0)<=a<b<=cuts[k]
        records[k].append(pack('<III',v,a,b))
    return {i:pack('<II',i,len(lst))+b''.join(lst) for i,lst in enumerate(records,1)}

def update(digest_state,pair,selection,blocks):
    value = repr(pair).encode('ascii')+b'\n'+pack('<I',len(selection))
    value += b''.join(blocks[k] for k in sorted(selection))
    digest_state.update(pack('<I',len(value))+value)

def check_stage3(stage,tk):
    v = read('integrated_'+stage)
    lock = read('integrated_lock')
    assert v['protocol']==lock
    check_files(lock['files'])
    if stage=='test':
        assert v['lock_sha']==digest(BASE/'integrated_lock.json')
    path = CACHE/f'OWA-depth-3-meta-{stage}.jsonl'
    assert v['verified']['source']['sha256']==digest(path)
    rng = random.Random(lock['seed']+2)
    audit_rng = random.Random(lock['seed'])
    totals = Counter()
    loads = {name:Counter() for name in v['conditions']}
    hashes = {name:sha256() for name in v['conditions']}
    for line in path.open(encoding='utf-8'):
        doc = json.loads(line)
        groups = compile_official(doc)
        n = len(groups)
        text = doc['theory']
        raw = project(text,spans(text),None,False)
        truth = all_histories(groups)
        totals.update(theories=1,source_rows=n,all_atoms=len(truth),
                      worlds=1+n+math.comb(n,2),
                      all_single=sum(len(z[1]) for z in truth.values()),
                      all_double=sum(len(z[2]) for z in truth.values()))
        roots = list(truth)
        whole = [(n,a) for a in roots]
        proofs = {}
        for a,((z,_),_) in zip(roots,candidate(raw,whole,'proof')):
            first = truth[a][0]
            strict(z,a,n,groups,first)
            proofs[a] = z
            totals.update(checked_reachable_dag=1,reachable_nodes=len(z[1]))
        for a,((z,_),_) in zip(roots,candidate(raw,whole,'history')):
            assert truth[a]==z
        questions = []
        for q in doc['questions'].values():
            a, = literals(q['representation'])
            assert (a in truth,flip(a) in truth)==(q['answer'] is True,q['answer'] is False)
            questions.append(a)
            totals.update(questions=1,known=int(a in truth or flip(a) in truth))
        query = [(n,a) for a in questions]+[(audit_rng.randint(1,n),a) for a in questions]
        audit_rng.shuffle(query)
        for (t,a),(signed,selected) in zip(query,candidate(raw,query,'proof')):
            valid = set()
            for key,z in zip((a,flip(a)),signed):
                label = cap(truth.get(key),t)
                assert bool(z)==bool(label)
                if z:
                    valid.update(strict(z,key,t,groups,label[0]))
                    totals.update(replayed=1,nodes=len(z[1]))
            assert valid==set(selected)
        rng.shuffle(questions)
        schedule = [(n if j==0 else rng.randint((n+1)//2,n), questions[j%len(questions)])
                    for j in range(max(lock['ks']))]
        workloads = {f'mixed.{k}':schedule[:k] for k in lock['ks']}
        workloads['final.8'] = [(n,a) for _,a in schedule[:8]]
        workloads['repeat.8'] = [schedule[0]]*8
        blocks = wire(tk,text) if tk else {}
        if tk:
            totals.update(source_ids=sum((len(v)-8)//12 for v in blocks.values()))
        for key,requests in workloads.items():
            projected = project(text,spans(text),requests,True)
            prefix_visits = sum(t for t,a in requests)
            times = {t for t,a in requests}
            for level in ('answer','proof','history'):
                name = key+'.'+level
                c = loads[name]
                c.update(private=prefix_visits,versions=sum(times),shared=n,cone=len(projected),
                         outputs=len(requests),deadlines=len(times),distinct_queries=len(set(requests)),
                         distinct_forms=len({a for t,a in requests}))
                unique = set()
                for (t,a),(signed,selected) in zip(requests,candidate(projected,requests,level)):
                    used = set()
                    for root,z in zip((a,flip(a)),signed):
                        h = cap(truth.get(root),t)
                        if level=='proof':
                            assert z==(proofs[root] if h else ())
                            if z:
                                used.update(strict(z,root,t,groups,h[0]))
                                totals.update(checked_scheduled_dag=1)
                        elif level=='history':
                            assert z==h
                            if h:
                                used.update(sent(h))
                        else:
                            assert z==((1,) if h else ())
                    assert used==set(selected) and all(1<=k<=t for k in used)
                    unique.update(used)
                    c.update(proved=int(any(signed)),sent_out=len(used))
                    if tk:
                        update(hashes[name],signed,used,blocks)
                        c.update(ids_out=sum((len(blocks[k])-8)//12 for k in used))
                c.update(selected=len(unique))
                if tk:
                    c.update(encoded=sum((len(blocks[k])-8)//12 for k in unique))
    expected = v['verified']['counts']
    for k in set(expected)&set(totals):
        assert expected[k]==totals[k],(k,expected[k],totals[k])
    assert v['sample']==sorted(random.Random(lock['seed']+5).sample(range(totals['theories']),192))
    result = {}
    for name,z in v['conditions'].items():
        c = loads[name]
        if tk:
            assert hashes[name].hexdigest()==z['byte_sha256'],name
        common = z['common']
        assert common==dict(visible_sources=c['private'],distinct_deadlines=c['deadlines'],
                            distinct_queries=c['distinct_queries'],distinct_forms=c['distinct_forms'])
        for m,raw in z['counts'].items():
            scan = m if m in ('private','versions','shared','cone') else ('cone' if m in ('words','cold') else 'shared')
            assert raw['visited']==c[scan]
            assert raw['parsed']==c['shared' if m=='versions' else scan]
            assert raw['requests']==c['outputs']
            assert raw['sweeps']==(c['outputs'] if m=='private' else c['deadlines'] if m=='versions' else totals['theories'])
            assert raw['proved']==c['proved']
            assert raw.get('selected',0)==c['sent_out' if m=='private' else 'selected']
            assert raw.get('sent_out',0)==c['sent_out']
            assert raw['bytes_out']==z['counts']['shared']['bytes_out']
            if tk:
                assert raw.get('ids_out',0)==c['ids_out']
                if m in ('private','shared','cone','versions'):
                    assert raw.get('encoded',0)==c['ids_out' if m=='private' else 'encoded']
        for m,sample in z['timing'].items():
            x = sample['samples']
            ratio = [a/b for a,b in zip(x,z['timing']['shared']['samples'])]
            assert len(x)==lock['repeats'] and median(x)==sample['ms']
            assert round(median(ratio),5)==sample['ratio_shared']
            assert sum(r<1 for r in ratio)==sample['wins_shared']
        if name.endswith('.history'):
            result[name] = {k:c[k] for k in ('outputs','deadlines','private','versions','shared','cone','proved','sent_out','selected')}
    return dict(counts=totals,conditions=len(loads),history=result,
                methods_checked=sum(len(z['timing']) for z in v['conditions'].values()))

def check_stage5(stage):
    v = read('temporal_'+stage)
    check_files(v['code'])
    path = CACHE/f'OWA-depth-5-meta-{stage}.jsonl'
    assert v['sources_sha']==digest(path)
    counts, distinct, totals = Counter(),Counter(),Counter()
    dist = Counter()
    for line in path.open(encoding='utf-8'):
        doc = json.loads(line)
        groups = compile_official(doc)
        n = len(groups)
        truth = all_histories(groups)
        g = graph(parse_theory(doc['theory'])[0])
        result = temporal_candidate(g)
        checked = {}
        for a,z in zip(g.atoms,result):
            if not z:
                continue
            f,s,p = z
            single = tuple(sorted((b.bit_length(),e) for b,e in s.items()))
            pair = tuple(sorted(((b&-b).bit_length(),b.bit_length(),x,y) for b,(x,y) in p.items()))
            checked[a] = (f,single,pair)
        assert truth==checked
        distinct.update(theories=1,sources=n,all_known=len(truth),independent_first_closures=1+n+math.comb(n,2))
        goals = set()
        for q in doc['questions'].values():
            a, = literals(q['representation'])
            assert (a in truth,flip(a) in truth)==(q['answer'] is True,q['answer'] is False)
            counts.update(questions=1)
            if q['answer']=='Unknown':
                counts.update(unknown=1)
                continue
            root = a if q['answer'] else flip(a)
            f,s,p = truth[root]
            goals.add(root)
            counts.update(proved=1,all_first_singles=len(s),all_any_pairs=len(p),
                          all_final_single=sum(v>n for i,v in s),all_final_pair=sum(v>n for i,j,u,v in p),
                          first_replaced=int(dict(s)[f]<=n),only_transient_pairs=sum(v<=n for i,j,u,v in p),
                          q_delayed_pair=int(any(u>f for i,j,u,v in p)),
                          q_transient_pair=int(any(v<=n for i,j,u,v in p)),
                          q_appears_and_lost_pair=int(any(u>f and v<=n for i,j,u,v in p)))
        for root in goals:
            f,s,p = truth[root]
            dist[str(len(p))] += 1
            distinct.update(goals=1,intervals=len(s)+len(p),singles=len(s),pairs=len(p),
                            transient_pairs=sum(v<=n for i,j,u,v in p),
                            late_pair=sum(u>f for i,j,u,v in p),
                            late_and_transient=sum(u>f and v<=n for i,j,u,v in p),
                            visible_single_cells=n*(n+1)//2,visible_pair_cells=math.comb(n+1,3))
        totals.update(world_prefixes=sum(1+t+math.comb(t,2) for t in range(1,n+1)))
    assert dist==v['pair_counts_distribution']
    for label,c in [('distinct',distinct),('counts',counts)]:
        for k,val in c.items():
            assert v[label][k]==val,(label,k,val,v[label][k])
    paired = {}
    for m,timing in v['timing'].items():
        x = timing['samples']
        assert len(x)==v['repeats'] and median(x)==timing['ms']
        ratio = [a/b for a,b in zip(x,v['timing']['sparse']['samples'])]
        paired[m] = dict(over_sparse=round(median(ratio),6),sparse_faster=sum(r>1 for r in ratio))
    return dict(questions=counts,targets=distinct,paired=paired,implied_prefix_cells=totals['world_prefixes'])

def check_stress():
    x = read('temstress_results')
    l = read('temstress_lock')
    check_files(l['sha256'])
    assert x['config_hash']==digest(BASE/'temstress_lock.json')
    y = read('temstress_sweep_results')
    q = read('temstress_sweep_lock')
    assert q['sha256']==[digest(BASE/f) for f in ('temstress_sweep.py','temstress_lock.json','temstress_results.json')]
    assert y['sha256']==digest(BASE/'temstress_sweep_lock.json')
    assert len(x['measurements'])==len(y['exact_peaks'])==76
    assert len(x['rss_fresh'])==36
    for row in x['measurements']:
        for t in row['timing']['us'].values():
            assert len(t['samples'])==row['timing']['rounds']
            assert t['median']==median(t['samples'])
    for row in y['matched']+y['fine']:
        r = [s/p for s,p in zip(row['samples']['sparse'],row['samples']['warm_packed'])]
        assert len(r)==13 and median(r)==row['median_ratio']
        decisive_sparse = median(r)<=1/1.10 and sum(x<1 for x in r)>=10
        decisive_packed = median(r)>=1.10 and sum(x>1 for x in r)>=10
        assert row['tag']==('sparse' if decisive_sparse else 'warm_packed' if decisive_packed else 'mixed')
    return dict(measurements=len(x['measurements']),matched=len(y['matched']),fine=len(y['fine']),
                rss_processes=len(x['rss_fresh']))

def verify_record():
    z = read('temporal_verify')
    check_files(z['code'])
    x = z['counts']
    y = read('temporal_test')
    assert z['input_sha']==y['sources_sha'] and z['tokenizer_sha']==y['tokenizer']
    assert sum(z['durations'].values())==x['distinct_pairs']
    assert sum(int(k)*v for k,v in z['durations'].items())==x['active_pair_prefixes']
    assert x['distinct_pairs']+x['multi_id_pairs_skipped']==y['distinct']['transient_pairs']
    assert x['unique_question_transient']==y['counts']['q_transient_native_pair']
    assert x['unique_question_delayed_and_transient']==y['counts']['q_appears_and_lost_native_pair']
    return dict(eligible=x['distinct_pairs'],skipped=x['multi_id_pairs_skipped'],
                prefix_pairs=x['tested_pair_prefixes'],active=x['active_pair_prefixes'])

def main():
    assert __debug__, 'Use Python without -O'
    parser = argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--no-tokenizer',action='store_true')
    args = parser.parse_args()
    assert not (args.no_tokenizer and args.save)
    files = ['integrated_lock','integrated_dev','integrated_test','temporal_dev','temporal_test',
             'temporal_verify','temstress_lock','temstress_results','temstress_sweep_lock','temstress_sweep_results']
    record = dict(script_sha=digest(Path(__file__)),
                  inputs={k:digest(BASE/(k+'.json')) for k in files},
                  challenges=challenges(),stress=check_stress(),raw_record=verify_record())
    for stage in ('dev','test'):
        record['temporal_'+stage] = check_stage5(stage)
        print('temporal',stage,record['temporal_'+stage]['targets'],flush=True)
    tk = None
    if not args.no_tokenizer:
        import tokenizers
        spec = read('integrated_lock')
        path = DEFAULT/'tokenizer.json'
        assert digest(path)==spec['tokenizer'] and tokenizers.__version__==spec['tokenizers']
        tk = tokenizers.Tokenizer.from_file(str(path))
    for stage in ('dev','test'):
        record['integrated_'+stage] = check_stage3(stage,tk)
        print('integrated',stage,record['integrated_'+stage]['counts'],flush=True)
    if args.save:
        OUT.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    elif tk is not None and OUT.is_file():
        assert record==json.loads(OUT.read_bytes())
    print('PASS', 'no byte digest recomputation' if tk is None else 'all 36 workload hashes reproduced')

if __name__=='__main__':
    main()

