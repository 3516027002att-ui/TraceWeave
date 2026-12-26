"""Lightweight consistency checks. Do not load the model or Parquet dataset."""
import json
from statistics import median
from fieldreuse_run import BASE,OUTPUT,REFERENCE,protocol

KINDS=('floor','prefix','split','joint','title')
def check(data):
    assert __debug__ and data['protocol']==protocol()
    ref=json.loads(REFERENCE.read_bytes())
    assert data['rank']['sha']==ref['measure']['ranking_sha']
    a=data['audit']
    assert a['packet']==ref['tokens']['packet_sha']
    assert a['setup']==dict(calls=12,native_ids=12,bytes_in=12)
    assert a['number_checks']==850
    floor=a['floor']
    assert floor==ref['tokens']['costs']
    f=a['delivered']
    assert f['questions']==data['rank']['counts']['questions']==3692
    assert f['ids']==ref['tokens']['counts']['picked_ids']
    assert f['bytes']==ref['tokens']['counts']['picked_bytes']
    assert f['rows']==ref['tokens']['counts']['picked_rows']
    assert f['rows']+f['over_budget']==f['attempted']==floor['calls']-f['questions']
    assert a['full_checks']['rows']==sum(a['all_events'].values())==data['rank']['counts']['candidates']==153030
    assert not any(k.startswith('fallback') for k in a['all_events'])
    s=a['stress']
    assert s['counts']==dict(pairs=2025,unsafe_no_guard=38,verified_packets=10125,budget_cases=35)
    assert all(x!=y for _,x,y in s['examples'])
    assert all(s['joint_events']['fallback_'+k]>0 for k in ('control','number','title'))
    tab=a['methods']
    w=ref['measure']['wire']['floor']
    assert set(tab)==set(KINDS)
    for m in KINDS:
        z=tab[m]
        c,e=z['costs'],z['events']
        if m=='floor':
            assert all(c[k]==floor[k] for k in c)
            continue
        assert z['checks']==dict(questions=3692,attempts=23583,all_traces_equal=3692)
        assert e['byte_skips']==floor['byte_skips'] and e['bound_skips']==floor['bound_skips']
        assert not any(k.startswith('fallback') for k in e)
        assert sum(v for k,v in e.items() if not k.endswith('_skips'))==f['attempted']
        if m in ('prefix','title'):assert c['calls']==floor['calls']
        if m=='joint':assert c['calls']==floor['calls']-e['both_hit']
        if m=='split':assert c['calls']==floor['calls']+e['both_miss']-e['both_hit']
    for unit,metric in (('native_ids','ids'),('bytes_in','bytes')):
        expect=floor[unit]-w['prefix']['raw'][metric]
        assert tab['prefix']['costs'][unit]==expect
        expect-=w['title']['within'][metric]
        assert tab['title']['costs'][unit]==expect
        expect-=w['sentence']['within'][metric]
        assert tab['joint']['costs'][unit]==tab['split']['costs'][unit]==expect
    assert tab['joint']['costs']['calls']==ref['independent']['joint_calls']['natural.1']['calls_including_questions']
    assert tab['joint']['events']==tab['split']['events']
    clock=data['clock']
    assert len(set(clock['question_ids']))==len(clock['question_ids'])==clock['n']==512
    assert len(clock['order'])==clock['rounds']==9
    assert median(clock['init_ms'])==clock['median_init_ms']
    for name,group in clock['methods'].items():
        assert all(sorted(o[name])==sorted(KINDS) for o in clock['order'])
        for m in KINDS:
            for k in ('wall','cpu'):
                obj=group[m][k]
                samples=obj['sample_ms']
                base=group['floor'][k]['sample_ms']
                assert len(samples)==clock['rounds'] and min(samples)>0
                rr=[x/y for x,y in zip(samples,base)]
                assert median(samples)/clock['n']==obj['median_ms_per_question']
                assert median(rr)==obj['median_paired_ratio']
                assert min(rr)==obj['min_ratio'] and max(rr)==obj['max_ratio']
                assert obj['wins']==sum(v<1 for v in rr)
    print('PASS frozen source, rank and packet hashes, 5 methods, 2 contracts, counts and paired timing arithmetic')

if __name__=='__main__':check(json.loads(OUTPUT.read_bytes()))
