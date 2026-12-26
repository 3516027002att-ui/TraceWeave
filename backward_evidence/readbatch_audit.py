"""Offline validation of both original post-hoc experiments. Standard library only."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import hashlib,json,math
import multiread_audit
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def read(s):return json.loads((ROOT/('readbatch_'+s+'.json')).read_text(encoding='utf8'))
def audit():
    assert __debug__
    multiread_audit.run()
    refs=dict(lock='929a28d11084e15ae23d31280cd5f3f70dd75030da6ae073736cf7c360b23e1e',
        results='9fa72f2440b366810684a468b220d5689ce937e53500b514c90889d06ab6db9b',
        resource='7457afd596cdfb2093fd1ec6de5a38b34a9f43a7621b535d3f690fb877028c22',
        summary='ebd948f3a8caf41de06f19ce4302edbbc85dfcae40ee36baf761a8f092033d3c',
        fused_lock='6334ac60d0b59c691630ce0445c277e53aab37221c52a1c9a8576b0df1303c6d',
        fused_results='3550a71e455410cf403de386cdb30377e33972ebcf455ef1df8ad9406db57713',
        fused_resource='4fabcf7f201ba286fa32aa7a53ee52e094ae8f48454b46583965a764276eb449')
    for file,v in refs.items():assert digest('readbatch_'+file+'.json')==v,file
    for file in ('resource','fused_resource'):assert read(file)['exit']==0
    p=read('lock')['protocol']
    f=read('fused_lock')['protocol']
    for file,ref in p['frozen'].items():assert digest(file)==ref,file
    assert f['script']==digest('readbatch_fused.py') and f['primary_hash']==refs['lock']
    s=read('summary')
    r=read('results')
    z=read('fused_results')
    assert digest('readbatch_summary.py')==s['script']
    assert r['trace']==s['trace']==digest('readbatch_trace.jsonl')
    assert z['trace']==digest('readbatch_fused_trace.jsonl')
    assert s['lock']==r['lock']==refs['lock'] and z['lock']==refs['fused_lock']
    assert r['counts']==s['counts']
    c=[Counter(),Counter()]
    duration=defaultdict(Counter)
    delay=defaultdict(list)
    work=defaultdict(Counter)
    with (ROOT/'multiread_trace.jsonl').open(encoding='utf8') as base, (ROOT/'readbatch_trace.jsonl').open(encoding='utf8') as x,(ROOT/'readbatch_fused_trace.jsonl').open(encoding='utf8') as y:
        for bl,xl,yl in zip(base,x,y,strict=True):
            b,a,h=map(json.loads,(bl,xl,yl))
            assert b['source']==a['source']==h['source']
            n=b['queries']
            target=b['methods']['bm25']['arms']['lazy']['work']
            assert len(a['cells'])==36 and len(h['cells'])==12
            for idx,content in enumerate([a,h]):
                counts=c[idx]
                counts.update(docs=1,questions=n)
                for name,item in content['cells'].items():
                    width,mode,policy=name.split('_')
                    w=int(width)
                    assert w in (1,2,4,8) and policy in p['policies']
                    expected=dict(zip(p['counts'],a['cells'][name]['work'],strict=True))
                    for k in ['bytes','title_ids','query_ids']:assert expected[k]==target[k]
                    assert expected['packets']==n
                    work[idx,name].update(expected)
                    if idx:
                        runs=item
                        assert all(v[-1]==expected['article_ids'] for v in runs)
                    else:
                        runs=item['runs']
                    assert len(runs)==7
                    labels=(p if not idx else f)['metrics']
                    for met,requests,*other in runs:
                        vals=dict(zip(labels,met,strict=True))
                        assert vals['total']>=vals['dispatch']+vals['wire']
                        assert len(requests)==n
                        if idx:assert requests[0]==vals['first']
                        for j in range(0,n,w):
                            sl=requests[j:j+w]
                            assert 0<sl[0]<=sl[-1]<=vals['total'] and sl==sorted(sl)
                        counts.update(streams=1,packets=n,bytes=expected['bytes'])
                    for j,label in enumerate(labels):
                        duration[idx,name][label]+=median(v[0][j] for v in runs)
                    delay[idx,name].extend(median(v[1][j] for v in runs) for j in range(n))
    assert c[0]==r['counts'] and c[1]==z['counts']
    for idx,tab in enumerate([s,z]):
        for name,cell in tab['cells'].items():
            ns=duration[idx,name]
            assert ns==(cell['sum_med'] if idx else cell['med'])
            a=sorted(delay[idx,name])
            assert median(a)==(cell['request_p50'] if idx else cell['request']['p50'])
            assert a[math.ceil(len(a)*.95)-1]==(cell['request_p95'] if idx else cell['request']['p95'])
            if idx:assert work[idx,name]['article_ids']==cell['article_ids']
            else:assert work[idx,name]==cell['work']
        for w in (1,2,4,8):
            a=f'{w}_thread_union'
            for p2 in ('snapshot','eager'):
                b=f'{w}_thread_{p2}'
                ratio=duration[idx,a]['total']/duration[idx,b]['total']
                model=tab['compared'][f'{w}_vs_{p2}'] if idx else tab['paired'][a+'_vs_'+b+'_total']
                assert ratio==model['ratio']
    print('PASS',*c,'packets',sum(v['packets'] for v in c))
if __name__=='__main__':audit()
