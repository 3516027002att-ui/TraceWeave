"""Read-only audit for delivered artifacts. Stdlib only, no network or model."""
import hashlib, json, math
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent
def digest(f):return hashlib.sha256((P/f).read_bytes()).hexdigest()
def read(s):return json.loads((P/('multiread_'+s+'.json')).read_text(encoding='utf8'))
def run():
    assert __debug__, 'Enable Python assertions'
    lock='738c6ca2ef8a9c97989e80cd81c175c8439ab617ff2b361fa6b0e2ac45a35590'
    assert digest('multiread_lock.json')==lock
    protocol=read('lock')['protocol']
    for path,s in protocol['code'].items():assert digest(path)==s,path
    assert digest('multiread_model.json')==protocol['weights']
    files={'summary':'e798d81b8de1ee58c68f822f75a1547ff3285c1f7e5af37dc7540b5a81bb66e0',
        'overlap':'e473ffdb33a1a5399250bc4d9eef792c31190433630069c3ec1530cdd0beaafb',
        'resource':'dd0777702ffc5fd6f1fab3ef3d652be1d9174be32a6d5172fe206e90beda4e8e',
        'train_stream_resource':'dace5f020c34bd4e1ff5bda6b9bfa63f825a1f2c619aac58180d3f6cde9c8b55',
        'verify_resource':'d4858a2a85c9705c872f98a14429a4ff6815e50888842613393cf99df58cc5d6',
        'summary_resource':'b9dcf0ade95120925f29af1d1aa89877d9a1ebadc2affaf77b307c9bfddae7f3',
        'overlap_resource':'4d3114196b91519ee82d7563ceb3da8e645a5f7ff2db6c0eb2ecb0bf89a753ab'}
    for f,s in files.items():
        assert digest('multiread_'+f+'.json')==s,f
        if f.endswith('resource'):assert read(f)['exit']==0
    z=read('summary');v=read('check');r=read('results');o=read('overlap')
    assert z['check']==digest('multiread_check.json') and v['results']==digest('multiread_results.json')
    assert o['script']==digest('multiread_overlap.py') and o['selftests']==870
    assert r['trace']==v['trace']==z['trace']==o['trace']==digest('multiread_trace.jsonl')
    assert z['lock']==r['lock']==v['lock']==o['frozen']==lock
    assert r['notices']==v['first_run_errors']==[]
    assert r['counts']['docs']==r['counts']['raw_docs'] and r['counts']['questions']==r['counts']['raw_queries']
    totals=Counter()
    methods=protocol['retrieval']
    arms=protocol['arms']
    seen=set()
    with (P/'multiread_trace.jsonl').open(encoding='utf8') as rows:
        for line in rows:
            article=json.loads(line)
            assert article['source'] not in seen
            seen.add(article['source'])
            totals.update(docs=1,questions=article['queries'],sentences=article['sentences'],options=article['options'])
            for method in methods:
                a=article['methods'][method]
                assert len(a['records'])==article['queries']
                assert a['arms']['eager']['sha']==a['arms']['lazy']['sha']
                assert a['arms']['separate']['sha']==a['arms']['index']['sha']
                selected=set()
                for q in a['records']:
                    assert sorted(q['rank'])==list(range(article['sentences']))
                    totals['rank_checks']+=1
                    top=set(q['rank'][:protocol['k']])
                    totals[method,'no_new']+=int(top<=selected)
                    selected.update(top)
                    hit=set(q['gold'])<=top
                    totals[method,'covered']+=int(hit)
                    totals[method,'multi']+=int(hit and q['multi'])
                    totals[method,'exact']+=int(q['pred']['selected']==q['answers'])
                totals[method,'unique']+=len(selected)
                assert len(selected)==a['arms']['lazy']['work']['article_fields']
                for arm in arms:
                    t=a['arms'][arm]
                    assert t['work']['bytes']==sum(t['packet_sizes'])
                    assert t['prefix_ns']==sorted(t['prefix_ns']) and t['prefix_ns'][-1]<=t['ns']['total']
                    totals.update(packets=len(t['packet_sizes']),streams=1,bytes=t['work']['bytes'])
                    totals[method,arm,'bytes']+=t['work']['bytes']
                    totals[method,arm,'ns']+=t['ns']['total']
                    totals[method,arm,'first']+=t['prefix_ns'][0]
    for k in ['docs','questions','options','sentences']:assert totals[k]==r['counts'][k],k
    for k in ['packets','streams','bytes','rank_checks','questions','docs']:assert totals[k]==v['counts'][k],k
    for name in methods:
        a=z[name]
        assert totals[name,'covered']==a['quality']['3']['counts']['covered']
        assert totals[name,'multi']==a['multi']['3']['counts']['covered']
        assert totals[name,'exact']==a['downstream']['selected']['counts']['exact']
        assert totals[name,'no_new']==a['shared']['no_new']
        assert totals[name,'unique']==a['shared']['unique_selected']
        for arm,b in a['totals'].items():
            assert totals[name,arm,'bytes']==b['work']['bytes']
            assert totals[name,arm,'ns']==b['time']['total']
            assert totals[name,arm,'first']==b['other']['first']
        for w,b in o[name]['stream'].items():
            assert b['coalesced']==a['totals']['lazy']['work']['article_ids']
            assert b['separate']==a['totals']['index']['work']['article_ids']
            assert b['common']==a['totals']['lazy']['work']['title_ids']+a['totals']['lazy']['work']['query_ids']
            assert b['coalesced']<=b['snapshot']<=b['separate']
            assert math.isclose(b['saved_all_ids'],1-(b['coalesced']+b['common'])/(b['snapshot']+b['common']))
    print('PASS', {k:v for k,v in totals.items() if isinstance(k,str)})
if __name__=='__main__':run()
