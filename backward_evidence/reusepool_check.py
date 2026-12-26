"""Direct per-batch set union cross-check plus a cheap saved-record audit."""
from __future__ import annotations
import json,sys,hashlib
from pathlib import Path
from statistics import median,mean
from collections import Counter

def partial(folder,names):
    from reusepool_group import derive
    from reusepool_extract import scan,checks
    from openhop_wire import quote
    conf=json.loads((folder/'reusepool_measure.json').read_bytes())
    sched,_,sig=derive([d['question'] for d in scan(True)],False)
    assert sig==conf['schedules']
    keys={name:{} for name in names}
    weights={k:[] for k in keys}
    rows={k:[] for k in keys}
    active=[]
    packet=hashlib.sha256()
    with (folder/'reusepool_tokens.tmp').open(encoding='utf8') as saved:
        for d in scan():
            uid,head,_,cost,trace,picked=json.loads(next(saved))
            assert uid==d['id']
            tokens=cost
            c=d['context']
            local={k:set() for k in keys}
            def add(name,key,amt):
                if name not in keys:return None
                # The primary counters use complete exact strings. Only this
                # independent lower-memory cross-check uses SHA-256 keys.
                b=key.encode() if isinstance(key,str) else repr(key).encode()
                n=keys[name].setdefault(hashlib.sha256(b).digest(),len(keys[name]))
                if n==len(weights[name]):weights[name].append(amt)
                assert weights[name][n]==amt
                local[name].add(n)
                return n
            lines=[]
            fields={}
            heads=set(trace)
            kept=set(picked)
            a=0
            for i,(title,sents) in enumerate(zip(c['title'],c['sentences'])):
                add('doc',(title,tuple(sents)),1)
                for j,s in enumerate(sents):
                    add('sent',s,len(s.encode()))
                    tail='\t'+quote(title)+'\t'+quote(s)+'\n'
                    wire=f'E\t{i}\t{j}'+tail
                    lines.append(wire)
                    full,pre,t,b,ok=tokens[a]
                    assert ok and full==pre+t+b
                    add('full',wire,full)
                    if a in heads:
                        add('floor',wire,full)
                        add('tail',tail,t+b)
                        u=add('floorTitle',title,t)
                        v=add('floorBody',s,b)
                        fields[a]=(u,v)
                    if a in kept:add('selected',wire,full)
                    a+=1
            msg=('Q\t'+quote(d['question'])+'\n'+''.join(lines[x] for x in picked)).encode()
            packet.update(len(msg).to_bytes(4,'big')+msg)
            active.append([fields[x] for x in trace])
            for key,chosen in local.items():rows[key].append(tuple(chosen))
    assert packet.hexdigest()==json.loads((folder/'reusepool_tokens.json').read_bytes())['packet_sha']
    del keys
    print('independent peak MiB',checks(),flush=True)
    def count(name,batch):
        vals=weights[name]
        docs=rows[name]
        s=0
        for part in batch:
            seen=set()
            for q in part:
                for code in docs[q]:
                    if code in seen:s+=vals[code]
                    else:seen.add(code)
        return s
    audit=Counter()
    for name,record,metric in [
        ('doc',conf['structure']['documents'],'n'),
        ('sent',conf['structure']['sentences'],'bytes'),
        ('full',conf['wire']['full']['line'],'ids'),
        ('floor',conf['wire']['floor']['line'],'ids'),
        ('tail',conf['wire']['floor']['without_position'],'ids'),
        ('floorTitle',conf['wire']['floor']['title'],'ids'),
        ('floorBody',conf['wire']['floor']['sentence'],'ids'),
        ('selected',conf['wire']['selected']['line'],'ids')]:
        if name not in names:continue
        truth=record['cross']
        n=len(rows[name])
        assert count(name,[range(n)])==truth['all'][metric]
        audit['global']+=1
        for typ,settings in sched.items():
            for k,batch in settings.items():
                key=f'{typ}.{k}'
                if typ=='random':
                    results=[count(name,p) for p in batch]
                    assert dict(avg=mean(results),minimum=min(results),maximum=max(results),median=median(results))==truth[key][metric]
                    audit['random_schedules']+=len(results)
                else:
                    assert count(name,batch)==truth[key][metric],(name,key)
                    audit['deterministic_schedules']+=1
    # Conditional call model. If neither field is cached, encode their joint
    # tail in one call and retain both fields. Otherwise encode only misses.
    def calls(batches):
        c=Counter()
        for group in batches:
            left=set()
            right=set()
            for q in group:
                for u,v in active[q]:
                    misses=int(u not in left)+int(v not in right)
                    c[misses]+=1
                    left.add(u)
                    right.add(v)
        return dict(both_miss=c[2],one_miss=c[1],both_hit=c[0],
                    calls_including_questions=c[2]+c[1]+len(active))
    modes={}
    if 'floorTitle' in names:
        modes={typ+'.'+str(k):calls(batches) for typ,settings in sched.items() if typ!='random'
               for k,batches in settings.items()}
        modes['all']=calls([range(len(active))])
    return dict(checks=audit,packet_sha=packet.hexdigest(),peak_mib=checks(),joint_calls=modes)

def independent(folder):
    import gc
    left=partial(folder,('doc','sent','full'))
    gc.collect()
    result=partial(folder,('floor','tail','selected','floorTitle','floorBody'))
    assert left['packet_sha']==result['packet_sha']
    result['checks'].update(left['checks'])
    print(result,flush=True)
    (folder/'reusepool_independent.json').write_text(json.dumps(result,indent=1),encoding='utf8')

def quick():
    from reusepool_run import OUT,BASE,sha
    obj=json.loads(OUT.read_bytes())
    for name,h in obj['protocol']['script_sha'].items():
        assert sha(BASE/name)==h,name
    t=obj['tokens']
    x=obj['measure']
    assert obj['independent']['packet_sha']==t['packet_sha']
    assert all(z['peak_mib']<400 for z in obj['resources'].values())
    assert t['counts']['questions']==3692 and t['counts']['fallback']==0
    assert t['prefix_combinations']==850 and len(t['prefix_table'])==12
    for c in x['operations'].values():
        assert len(c['samples_ms'])==5 and median(c['samples_ms'])==c['median_ms']
    channels=[*x['structure'].values(),*(r for z in x['wire'].values() for r in z.values())]
    for ch in channels:
        r=ch['cross']
        assert ch['raw']['n']-ch['within']['n']-ch['distinct_keys']==r['all']['n']
        for field in ch['raw']:
            for typ in ['natural','paired']:
                v=[r[f'{typ}.{k}'][field] for k in (1,2,4,8)]
                assert v[0]==0 and v==sorted(v)
            for key,row in r.items():
                value=row[field]
                if key.startswith('random.'):
                    assert 0<=value['minimum']<=value['avg']<=value['maximum']<=r['all'][field]
                else:
                    assert 0<=value<=r['all'][field]
                    if key.startswith(('natural.','window64.')):assert value<=r['ceiling.64'][field]
    for mode,r in x['wire'].items():
        for m in ('bytes','ids'):
            assert r['line']['raw'][m]==sum(r[k]['raw'][m] for k in ('prefix','title','sentence','fallback'))
    print('PASS',len(channels),'channels, script digests, group timings, bounds and deterministic nesting')
    print('Independent checks',obj['independent']['checks'])
    print('Peaks',obj['resources'])
if __name__=='__main__':
    assert __debug__
    if len(sys.argv)>1:
        assert sys.argv[1]=='--independent'
        independent(Path(sys.argv[2]))
    else:quick()
