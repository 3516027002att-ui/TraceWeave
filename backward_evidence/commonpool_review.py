"""Independent replay of the merged-pool experiment, including its serialized output.
Run 'python -B commonpool_review.py'. It reads only public HotpotQA rows and
the frozen lexical tree text, audit logs and tokenizer. It uses no production
module, Booster, GPU or neural model. The parquet reader exits before the
tokenizer is created. The two intermediate controls are post hoc diagnostics.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256,file_digest
from statistics import median
from math import exp,isclose,isfinite
from struct import Struct
from itertools import chain
import json,re,sys,tempfile,subprocess,random,unicodedata
import psutil

ROOT=Path(__file__).parent.resolve()
DATA=Path(tempfile.gettempdir())/'openo1-ev-hotpot-181313'/'dev.parquet'
TOKEN=Path.home()/'.cache/huggingface/hub/models--Mapika--decider-0.8b/snapshots/1ea54127d3bd52f6d753d9257b32a6380b873907/tokenizer.json'
ARMS=('private','lines','index','metadata','post')
WIDTHS=(1,2,4,8)
WORD=re.compile(r'[^\W_]+')
STOP=set('''a the of an and is was were are or by in at as on into out to from its it for has also
have had be do does who which there this what when why how where did that his her their
whose both which all with he she its they about in than but can at being been first last two
between any so other most during known many number named name year born former more earlier
you they those these that no same s d t film'''.split())
FLOAT=Struct('<29f')
ESC=str.maketrans({'\\':r'\\','\n':r'\n','\t':r'\t','\r':r'\r'})
def digest(file):
    with (ROOT/file).open('rb') as f:return file_digest(f,'sha256').hexdigest()
def load(file):
    return json.loads((ROOT/file).read_bytes())
def memory():
    p=psutil.Process()
    if hasattr(psutil,'BELOW_NORMAL_PRIORITY_CLASS'):p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    v=psutil.virtual_memory().available>>20
    if v<500 or p.memory_info().rss>256*2**20:raise MemoryError((v,p.memory_info().rss>>20))
def sample(uid):
    return int.from_bytes(sha256(b'OpenO1 7: '+uid.encode()).digest()[:4],'big')%10>=5
def pickkey(uid):
    return sha256(b'OpenO1 common 4 '+uid.encode()).digest()
def extract():
    import pyarrow.parquet as pq
    source=pq.ParquetFile(DATA)
    ids=set()
    for block in source.iter_batches(columns=['id'],batch_size=256,use_threads=False):
        for uid in block.column(0).to_pylist():
            assert uid not in ids
            ids.add(uid)
    audit={uid for uid in ids if sample(uid)}
    selected=set(sorted(audit,key=pickkey)[:256])
    out={}
    cols=['id','context','question','supporting_facts','type']
    for j,block in enumerate(source.iter_batches(columns=cols,batch_size=24,use_threads=False)):
        if j%32==0:memory()
        for i,uid in enumerate(block.column(0).to_pylist()):
            if uid in selected:out[uid]=block.slice(i,1).to_pylist()[0]
    assert set(out)==selected
    sys.stdout.buffer.write(json.dumps([len(ids),len(audit),[out[x] for x in sorted(selected,key=pickkey)]],
                                        ensure_ascii=False,separators=(',',':')).encode())
def quantile(v,p):
    vals=sorted(v)
    r=(len(vals)-1)*p
    i=int(r)
    return vals[i]+(r-i)*(vals[min(i+1,len(vals)-1)]-vals[i])
def times(t):
    assert t['rounds']==5 and t['n']==128
    methods=t['methods']
    keys=[f'{w}/{batch}/{arm}' for w in WIDTHS for batch in (['batch'] if w==1 else ['batch','threads']) for arm in ARMS]
    assert set(keys)==set(methods)
    for key,z in methods.items():
        rows=z['by_octet_ms']
        wall=z['elapsed_ms']
        assert len(rows)==len(wall)==len(z['process_ms'])==5
        assert all(x>0 and isfinite(x) for x in z['process_ms'])
        assert all(len(x)==16 and min(x)>0 for x in rows)
        assert all(isclose(sum(x),y,abs_tol=1e-8) for x,y in zip(rows,wall))
        v=[median(column) for column in zip(*rows)]
        m=median(wall)
        for a,b in zip(('median_ms','ms_per_question','throughput_qps','p50_octet_ms','p95_octet_ms'),
                       (m,m/128,128000/m,median(v),quantile(v,.95)),strict=True):
            assert isclose(z[a],b,rel_tol=1e-12,abs_tol=1e-9),(key,a,b,z[a])
    summary={}
    for base in sorted({key.rsplit('/',1)[0] for key in keys}):
        z={arm:methods[f'{base}/{arm}'] for arm in ARMS}
        m={a:x['median_ms']/128 for a,x in z.items()}
        win=min(m,key=m.get)
        pairs={}
        for x,y in [('private',win),('private','index'),('private','post'),('metadata','post'),('index','post')]:
            r=[a/b for a,b in zip(z[x]['elapsed_ms'],z[y]['elapsed_ms'])]
            pairs[f'{x}_over_{y}']=dict(median_totals_ratio=m[x]/m[y],round_ratios=r,
                faster_rounds=sum(u>1 for u in r),
                faster_octet_medians=sum(median(a)>median(b)
                    for a,b in zip(zip(*z[x]['by_octet_ms']),zip(*z[y]['by_octet_ms']))))
        summary[base]=dict(ms_per_question=m,fastest=win,ratios=pairs)
    resource=load('commonpool_resource_time.json')
    assert resource['exit']==0 and resource['command']==['commonpool_bench.py','timing']
    cpu=[x['cpu_pct'] for x in resource['samples']]
    ram=[x['ram_available_mib'] for x in resource['samples']]
    elapsed=sum(sum(row['elapsed_ms']) for row in methods.values())/1000
    assert elapsed<resource['duration_s']
    return dict(methods=len(keys),round_totals=len(keys)*5,octet_records=len(keys)*5*16,
        verified_fields=len(keys)*5,wall_seconds=elapsed,whole_process_seconds=resource['duration_s'],
        host_cpu_percent=[min(cpu),median(cpu),max(cpu)],available_ram_mib=[min(ram),median(ram),max(ram)],
        summary=summary)
def trees():
    blob=(ROOT/'openhop_skim.txt').read_text(encoding='utf8')
    assert 'objective=binary sigmoid:1' in blob
    forest=[]
    for t in re.split(r'(?m)^Tree=\d+\n',blob)[1:]:
        row=dict(x.split('=',1) for x in t.split('\n\n',1)[0].splitlines() if '=' in x)
        assert row['num_cat']=='0' and set(row['decision_type'].split())=={'2'}
        left,right,col=[list(map(int,row[k].split())) for k in ('left_child','right_child','split_feature')]
        cut=list(map(float,row['threshold'].split()))
        leaves=list(map(float,row['leaf_value'].split()))
        assert len(left)==len(right)==len(col)==len(cut)==len(leaves)-1
        forest.append((list(zip(col,cut,left,right)),leaves))
    assert len(forest)==72
    return forest
def prob(forest,X):
    # This frozen file has only numerical tests, no missing inputs, one output.
    r=0.
    for nodes,leaf in forest:
        p=0
        while p>=0:
            j,b,le,gt=nodes[p]
            p=le if X[j]<=b else gt
        r+=leaf[~p]
    return 1/(1+exp(-r))
def phrases(text):
    return tuple(WORD.findall(text.casefold()))
def intext(k,v):
    return bool(k) and any(v[i:i+len(k)]==k for i in range(len(v)-len(k)+1))
def field(*xs):
    return '\t'.join(str(x).translate(ESC) for x in xs)+'\n'
def ids(tok,s):
    return tok.encode(s,add_special_tokens=False).ids
def lower(text):
    if '<' in text:return 1
    import regex
    return 3+len(regex.findall(r'\p{L}+|\p{N}',unicodedata.normalize('NFC',text)))
def pool(entries,tok):
    titles=[]
    bodies=[]
    for d in entries:
        for t,row in zip(d['context']['title'],d['context']['sentences'],strict=True):
            if t in titles:
                assert row==bodies[titles.index(t)]
                continue
            titles.append(t)
            bodies.append(row)
    docs=list(range(len(titles)))
    names=[phrases(re.sub(r'\s*\([^()]*\)\s*$','',t)) or phrases(t) for t in titles]
    terms=[set(x)-STOP or set(x) for x in names]
    where=[(i,j) for i,row in enumerate(bodies) for j in range(len(row))]
    fields=[field('E',i,j,titles[i],bodies[i][j]) for i,j in where]
    strings=[phrases(bodies[i][j]) for i,j in where]
    words=[set(seq) for seq in strings]
    by=[[k for k,(d,j) in enumerate(where) if d==i] for i in docs]
    docset=[terms[i].union(*(words[k] for k in by[i])) for i in docs]
    dest=[]
    for k,(i,j) in enumerate(where):
        targets={a for a,key in enumerate(names) if a!=i and key and
            (len(key)>1 or (key[0] not in STOP and len(key[0])>1))
            and key[0] in words[k] and intext(key,strings[k])}
        dest.append(targets)
    children=[set().union(*(dest[k] for k in by[i])) for i in docs]
    parents=[{a for a in docs if i in children[a]} for i in docs]
    keys=[(titles[i],j) for i,j in where]
    assert len(set(keys))==len(keys)
    enc=[ids(tok,s) for s in fields]
    cost=[len(s.encode()) for s in fields]
    lb=[lower(s) for s in fields]
    assert all(u<=len(v) and 6<=len(v) and b>=8 for u,v,b in zip(lb,enc,cost))
    return locals()
def ranked(P,question,forest):
    text=phrases(question)
    query=set(text)-STOP
    overlap=[len(query&w) for w in P['words']]
    title=[len(query&w) for w in P['terms']]
    full=[int(intext(n,text)) for n in P['names']]
    shared=[len(query&w) for w in P['docset']]
    alpha=[3*full[i]+title[i]+title[i]/max(len(P['terms'][i]),1)+.3*shared[i] for i in P['docs']]
    globalmax=max(alpha)
    roles=int(bool(set(text)&{'or','same','both'}))
    points=[]
    for i in P['docs']:
        count=len(P['terms'][i])
        h=title[i]
        peak=max((overlap[j] for j in P['by'][i]),default=0)
        start=[count,h,h/max(1,count),shared[i],shared[i]-h,full[i],alpha[i]-globalmax,peak,len(P['by'][i]),
               int(alpha[i]==globalmax),sum(full),len(query),roles]
        for near in (P['parents'][i],P['children'][i]):
            start.extend([len(near),max((alpha[t] for t in near),default=0),
                max((len((P['docset'][t]-P['docset'][i])&query) for t in near),default=0)])
        last=set()
        for k in P['by'][i]:
            s,words=P['strings'][k],P['words'][k]
            novel=query&(words-P['terms'][i])
            v=start+[P['where'][k][1],len(s),overlap[k],len(novel),overlap[k]/max(len(s),1),
                     len(words&P['terms'][i]),overlap[k]-peak,len(novel-last),len(P['dest'][k]),
                     max((alpha[t] for t in P['dest'][k]),default=0)]
            assert len(points)==k
            points.append(prob(forest,FLOAT.unpack(FLOAT.pack(*v))))
            last=words
    order=sorted(range(len(points)),key=lambda j:-points[j])
    return order,dict(title_word_hits=sum(title),doc_word_hits=sum(shared),
                      post_occurrences=sum(overlap),touched_rows=sum(bool(x) for x in overlap))

def output(P,Q,order,gold,trace=False):
    head=field('Q',Q)
    toks=ids(P['tok'],head)
    size=len(head.encode())
    assert len(toks)<=256 and size<=1024
    scans=[];checks=[];requests=[]
    chosen=[]
    for k in order:
        n,l=P['cost'][k],len(P['enc'][k])
        if trace and len(toks)<=250 and size<=1016:
            scans.append(k)
            if size+n<=1024:
                test=256-len(toks)<min(n,80)
                if test:checks.append(k)
                if not test or P['lb'][k]<=256-len(toks):requests.append(k)
        if len(toks)+l<=256 and size+n<=1024:
            chosen.append(k)
            toks.extend(P['enc'][k])
            size+=n
    packet=head+''.join(P['fields'][k] for k in chosen)
    assert ids(P['tok'],packet)==toks and len(packet.encode())==size
    taken={P['keys'][k] for k in chosen}
    signature=sha256(json.dumps([order,chosen,toks,packet],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    return dict(hit=int(gold<=taken),gold_selected=len(taken&gold),rows=len(chosen),ids=len(toks),bytes=size,
                chosen=chosen,sig=signature,scans=scans,checks=checks,requests=requests)
def replay_cost(t,P,block,arm):
    z=len(P['where'])
    t.update(questions=len(block),groups=1,docs=len(P['docs']),sentences=z,raw_docs=sum(len(d['context']['title']) for d in P['entries']),
             indexed_rows=z*(len(block) if arm in ('private','lines') else 1),ranked_rows=z*len(block),
             post_build=sum(len(s-STOP) for s in P['words']) if arm=='post' else 0)
    for out,stats,head in block:
        if arm=='post':t.update(stats)
        t.update(head_ids=len(ids(P['tok'],head)),head_bytes=len(head.encode()),submitted_ids=out['ids'],
                 submitted_bytes=out['bytes'],submitted_rows=out['rows'])
    scans,checks,requests=([k for out,_,_ in block for k in out[name]] for name in ('scans','checks','requests'))
    built=set(scans) if arm in ('metadata','post') else scans
    bounded=set(checks) if arm in ('metadata','post') else checks
    calls=requests if arm=='private' else set(requests)
    t.update(scans=len(scans),rows_built=len(built),row_bytes_built=sum(P['cost'][k] for k in built),
             floors=len(bounded),bound_checks=len(checks),row_requests=len(requests),row_calls=len(calls),
             row_ids=sum(len(P['enc'][k]) for k in calls),row_requested_ids=sum(len(P['enc'][k]) for k in requests),
             row_input=sum(P['cost'][k] for k in calls))
def summary(results):
    aggregate=defaultdict(Counter)
    steps=defaultdict(Counter)
    types=defaultdict(Counter)
    for d in results:
        for name,v in d['outcomes'].items():
            aggregate[name].update(v)
        for x,y in (('own','renumbered'),('renumbered','reranked'),('reranked','merged'),('own','merged')):
            a,b=d['outcomes'][x]['hit'],d['outcomes'][y]['hit']
            steps[x+'_'+y][str(a)+str(b)]+=1
        types[d['type']].update(n=1,own=d['outcomes']['own']['hit'],merged=d['outcomes']['merged']['hit'])
    diff=[sum(x['outcomes']['merged']['hit']-x['outcomes']['own']['hit'] for x in results[i:i+8])
          for i in range(0,len(results),8)]
    # Descriptive octet bootstrap, assuming random octets are exchangeable.
    rng=random.Random(937447)
    draws=[sum(rng.choices(diff,k=len(diff)))/len(results) for _ in range(10000)]
    return dict(n=len(results),by_stage=aggregate,by_pair=steps,by_type=types,octet_differences=diff,
                octet_bootstrap=[quantile(draws,p) for p in (.025,.975)],
                totals={k:sum(x[k] for x in results) for k in ('gold','own_candidates','merged_candidates','own_feasible','merged_feasible')})
def useful(P,question,gold):
    keys={t:i for i,t in enumerate(P['keys'])}
    chosen=[keys[x] for x in sorted(gold)]
    text=field('Q',question)+''.join(P['fields'][k] for k in chosen)
    return int(len(ids(P['tok'],text))<=256 and len(text.encode())<=1024)
def witness(P,order,kset,gold):
    return [dict(index=k,source_doc=P['where'][k][0],sentence=P['where'][k][1],
                 gold=P['keys'][k] in gold,external=k not in kset,
                 ids=len(P['enc'][k]),bytes=P['cost'][k]) for k in order]
def main():
    if not __debug__:raise RuntimeError('Enable Python assertions')
    memory()
    check=load('commonpool_check.json')
    t=load('commonpool_time.json')
    lock=load('openhop_lock.json')
    meta=check['meta']
    assert t['meta']==meta and t['check']==digest('commonpool_check.json')
    assert meta['lock']==digest('openhop_lock.json')
    assert digest(DATA)==lock['source']==meta['dataset'] and digest(TOKEN)==lock['tokenizer']
    assert digest('openhop_cases.jsonl')==meta['audit']==load('openhop_audit.json')['cases_sha']
    assert digest('openhop_skim.txt')==meta['model']==load('openhop_design.json')['models']['skim']['sha']
    for name,x in {**lock['hash_files'],**meta['files']}.items():assert digest(name)==x,name
    timer=times(t)
    forest=trees()
    total,naudit,items=json.loads(subprocess.check_output([sys.executable,'-B',__file__,'--extract']))
    assert [d['id'] for d in items]==list(check['rows']) and len(items)==256
    labels={}
    with (ROOT/'openhop_cases.jsonl').open(encoding='utf8') as raw:
        for line in raw:
            uid,ok,new,n,a=json.loads(line)
            assert uid not in labels and sample(uid)
            labels[uid]=(ok,n,a['skim'])
    assert len(labels)==naudit and sorted(labels,key=pickkey)[:256]==list(check['rows'])
    memory()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(TOKEN))
    costs=defaultdict(Counter)
    comparisons=Counter()
    allrows=[]
    exceptions={}
    cnt=Counter()
    titles=Counter()
    gold_titles=Counter()
    for pos in range(0,len(items),8):
        memory()
        block=items[pos:pos+8]
        P=pool(block,tok)
        pointers={s:k for k,s in enumerate(P['keys'])}
        original_docs=sum(len(d['context']['title']) for d in block)
        cnt.update(raw_docs=original_docs,merged_docs=len(P['titles']),merged_sentences=len(P['where']))
        titles.update(set(P['titles']))
        gold_titles.update(set(chain.from_iterable(d['supporting_facts']['title'] for d in block)))
        details=[]
        for d in block:
            uid,Q=d['id'],d['question']
            ok,n,old=labels[uid]
            sf=d['supporting_facts']
            gold=set(zip(sf['title'],sf['sent_id'],strict=True))
            A=pool([d],tok)
            assert ok and n==len(gold)>0 and gold<=set(A['keys']) and gold<=set(P['keys'])
            order,_=ranked(A,Q,forest)
            common,ops=ranked(P,Q,forest)
            orig=output(A,Q,order,gold)
            assert [orig[k] for k in ('hit','ids','bytes','chosen')]==old,uid
            moved=[pointers[A['keys'][k]] for k in order]
            available=set(moved)
            same=output(P,Q,moved,gold)
            restricted_order=[k for k in common if k in available]
            restricted=output(P,Q,restricted_order,gold)
            merged=output(P,Q,common,gold,True)
            wanted=[merged['sig'],orig['hit'],merged['hit'],len(common),len(gold),merged['ids'],merged['bytes']]
            assert check['rows'][uid]==wanted,(uid,check['rows'][uid],wanted)
            details.append((merged,ops,field('Q',Q)))
            stages={'own':orig,'renumbered':same,'reranked':restricted,'merged':merged}
            brief={s:{key:v[key] for key in ('hit','rows','ids','bytes','gold_selected')} for s,v in stages.items()}
            allrows.append(dict(id=uid,type=d['type'],gold=len(gold),own_candidates=len(order),merged_candidates=len(common),
                                own_feasible=useful(A,Q,gold),merged_feasible=useful(P,Q,gold),outcomes=brief))
            mapped=[pointers[A['keys'][k]] for k in orig['chosen']]
            if orig['hit']!=same['hit'] or restricted['hit']<merged['hit']:
                exceptions[uid]=dict(
                    head=[len(ids(tok,field('Q',Q))),len(field('Q',Q).encode())],
                    own_mapped=witness(P,mapped,available,gold),
                    renumbered=witness(P,same['chosen'],available,gold),
                    reranked=witness(P,restricted['chosen'],available,gold),
                    merged=witness(P,merged['chosen'],available,gold))
            cnt.update(original_sentences=len(order),
                 renumbering_changed=mapped!=same['chosen'],
                 original_reorderings=moved!=restricted_order,
                 reordering_changed=same['chosen']!=restricted['chosen'],
                 feasible_changed=allrows[-1]['own_feasible']!=allrows[-1]['merged_feasible'],
                 other_document_rows=sum(k not in available for k in merged['chosen']),
                 affected_by_external=any(k not in available for k in merged['chosen']))
            comparisons.update(ranks=1,features=len(common)*29,scores=len(common),ids=merged['ids'],bytes=merged['bytes'])
        for w in WIDTHS:
            for i in range(0,8,w):
                for arm in ARMS:replay_cost(costs[f'{w}/{arm}'],P,details[i:i+w],arm)
        if pos%64==0:print('checked',pos+8,'RSS MiB',psutil.Process().memory_info().rss>>20,flush=True)
    assert set(costs)==set(check['costs'])
    for name,r in costs.items():
        assert dict(r)==check['costs'][name],(name,r,check['costs'][name])
    assert {k:v*len(costs) for k,v in comparisons.items()}==check['comparisons']
    stats=summary(allrows)
    assert check['own']==stats['by_stage']['own']['hit'] and check['common']==stats['by_stage']['merged']['hit']
    cnt.update(repeated_titles_between_octets=sum(v>1 for v in titles.values()),
               repeated_gold_titles_between_octets=sum(v>1 for v in gold_titles.values()))
    result=dict(script=digest(Path(__file__)),checks={f:digest(f) for f in ['commonpool_check.json','commonpool_time.json',
                'commonpool_resource_time.json','openhop_cases.jsonl','openhop_skim.txt','openhop_lock.json']},
                dataset=digest(DATA),tokenizer=digest(TOKEN),source_questions=total,audit=naudit,
                replayed_own=len(allrows),replayed_common_signatures=comparisons['ranks'],verified_counter_maps=len(costs),
                distinct_workload=comparisons,matching_twenty_way_totals=check['comparisons'],pool=cnt,
                full=stats,timed_subset=summary(allrows[:128]),timing=timer,
                notes='Offline reconstruction from the published rows. Packet signatures do not contain scores or feature matrices. The two intermediate controls and block bootstrap are descriptive.',
                exception_examples=exceptions,cases=allrows)
    (ROOT/'commonpool_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print(json.dumps([cnt,stats,result['timed_subset']],indent=1))
if __name__=='__main__':
    if sys.argv[1:]==['--extract']:extract()
    else:main()

