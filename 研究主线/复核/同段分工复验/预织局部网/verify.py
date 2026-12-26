"""Read-only checks. Default never loads weights or calls an external service."""
from pathlib import Path
import sys,hashlib,json,subprocess,os
B=Path(__file__).resolve().parent
C=B/'continuous'
A=B/'binding'
MODELS=('qwen','dec','bloom','smol')
def read(f):return json.loads(f.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def locked(folder,expected):
    assert sha(folder/'seal.json')==expected
    entries=read(folder/'seal.json')
    assert set(entries['native'])==set(MODELS)
    for key,h in entries['pins']['files'].items():assert sha(B.parent.parent/key)==h
    if folder!=B:assert entries['pins']['prior']==sha(B/'engine.py')
    result={}
    for m in MODELS:
        p=lambda s:folder/(m+'.'+s)
        if not p('start.json').exists():
            assert not any(p(n).exists()for n in ('guard.json','input.json','states.npz','log','json','proposals.json','proposals.lock.json'))
            result[m]='pending'
            continue
        g=read(p('guard.json'))
        assert g['status']=='ok' and g['exit']==0 and g['key']==m
        assert g['start_free']>=2350 and g['min_free']>=1750 and g['peak']<=850 and g['seconds']<=300
        assert set(g['files'])=={m+'.'+n for n in ('json','input.json','states.npz','start.json','log')}
        for name,h in g['files'].items():assert sha(folder/name)==h
        meta=read(p('json'))
        assert meta['seal']==g['seal']==read(p('start.json'))['seal']==expected
        assert meta['states']==g['files'][m+'.states.npz'] and meta['blocks']==12
        assert meta['weight']==read(B/'seal.json')['pins']['models'][m]['expected_sha256']
        assert meta['free']>=1750 and meta['peak']<=850 and meta['seconds']<=300 and set(meta['threads'])=={1}
        ids=read(p('input.json'))
        assert meta['nodes']==ids['nodes']<=1600
        digest=hashlib.sha256(json.dumps(ids,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()
        assert digest==entries['native'][m]
        assert p('proposals.json').exists()==p('proposals.lock.json').exists()
        if p('proposals.json').exists():
            r=read(p('proposals.lock.json'))
            assert sha(p('proposals.json'))==r['score'] and r['seal']==expected
            result[m]='proposals'
        else:result[m]='states'
    print('verified',folder.name,result,flush=True)
    return list(result.values())
def jobs_run(jobs):
    for job in jobs:
        script,*args=job.split()
        proc=subprocess.run([sys.executable,'-B','-X','utf8',str(B/script),*args],cwd=B,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
        if proc.returncode:raise RuntimeError(job+' failed\n'+proc.stdout[-2300:])
        print('PASS',job,flush=True)
def diagnostics():
    import paired,factor,center,instance,join,join_score,outside,isolate
    for module in (paired,factor,center):
        assert module.run()==read(B/(module.__name__+'.json'))
    for tag in ('text','fixed'):isolate.verify(tag)
    for kind in ('text','all'):
        if kind=='all' and not (C/'all.checked.json').is_file():continue
        if kind=='all':isolate.verify('stream')
        assert instance.run(kind)==read(B/('instance.'+kind+'.json'))
        path,_=join.saved(kind)
        assert join.run(kind)==read(path)
        assert join_score.run(kind)==read(B/('join.'+kind+'.checked.json'))
        assert outside.run(kind)==read(B/('outside.'+kind+'.json'))
    print('PASS paired, factor, center, instance, joined proposals, empty cells, missing candidate')
    assert sha(A/'key.json')=='0e2f052dcfb30d3bbc98e40275354650ab698103abe168bdc3ea9c51e0321b24'
    assert sha(A/'common.plan.json')=='7ed60f7282b01afe33aa4fd81b7fea3b225c62ef57bc3d199e2bf0be87c7e14c'
    jobs_run(['continuous/build.py check','continuous/propose.py check text','continuous/reverse.py check',
              'binding/make.py check','binding/grade.py key','binding/common.py plan','binding/common_score.py self'])
    if (A/'results.json').exists():
        jobs_run(['binding/grade.py check','binding/common_score.py check'])
    else:print('No binding model result sealed.')
def quick():
    import reference,build,judge,table,compare,coverage,bias
    assert reference.data()==read(B/'graph.json')
    assert build.build()==read(B/'passages.json')
    assert judge.pins()==read(B/'judge.lock.json')['files']
    assert judge.labels()==read(B/'judge.lock.json')['labels']
    assert judge.score()==read(B/'results.json')
    assert compare.verify()==read(B/'cross_checked.json')
    assert table.table()==(B/'matrix.tsv').read_text(encoding='utf-8-sig')
    for filename in ('coverage','bias'):
        d=read(B/(filename+'.json'))
        for name,h in d['pins'].items():assert sha(B/name)==h
    cov=coverage.report()
    assert cov['out']==read(B/'coverage.json')['out']
    assert bias.build()==read(B/'bias.json')['detail']
    for name in ['swap','local_checked','cross_checked']:
        assert (B/(name+'.json')).is_file()
    d=read(B/'swap.json')
    assert d['script']==sha(B/'swap.py') and d['plan']==sha(B/'swap.md') and d['original']==sha(B/'local_checked.json')
    r=read(B/'local_checked.json')
    assert r['verification']==sha(B/'local_check.py') and r['receipt']==sha(B/'replay1/output/receipt.json')
    assert r['cells']==320 and r['raw_sign_diffs']==0 and r['local_lock']==sha(B/'local.lock.json')
    s=read(B/'replay1/output/receipt.json')
    assert s['source']==sha(B/'replay1/cue.py') and s['output']==sha(B/'replay1/output/cues.json')
    for file,h in read(B/'local.lock.json')['pins'].items():assert sha(B.parent.parent/file)==h
    run=read(B/'replay1/run.json')
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert s['run']==sha(B/'replay1/run.json')and s['inputs']==run['inputs'] and s['unchanged']and not s['exit']
    assert locked(B,'5794ff56b43433ac618b87327990a6087d1ee3b9c8bc715965d2d18fba750406')==['states']*4
    stream=locked(C,'78380ddf62c2c95a6a0549d04830ecf3b00f7cf970810385d4728dfab7048f3f')
    binding=locked(A,'603e0290a8b22f99e69de854e23fa4dd7eb2d51c7055f9ccf5583c785c71976f')
    if (C/'all.checked.json').exists():assert stream==['proposals']*4
    if (A/'results.json').exists():assert binding==['proposals']*4
    assert read(B/'predictions.lock.json')['output']==sha(B/'predictions.json')
    assert read(B/'results.lock.json')['results']==sha(B/'results.json')
    assert read(B/'cross_checked.json')['scores']==28224
    assert len(read(B/'graph.json')['edges'])==19 and len(read(B/'graph.json')['nodes'])==21
    assert len(read(B/'predictions.json'))==5 and len(table.table().splitlines())==265
    assert read(B/'results.lock.json')['judge']==sha(B/'judge.lock.json') and read(B/'results.lock.json')['predictions']==sha(B/'predictions.lock.json')
    assert read(B/'judge.lock.json')['utc'][:19]<=read(B/'predictions.lock.json')['utc'][:19]
    sys.path.insert(0,str(C))
    import assess,audit,reverse
    assert assess.calc('text')==read(C/'text.checked.json')
    assert audit.extra()==read(C/'extra.json')
    assert reverse.verify(read(C/'reverse.json'))==[38,48]
    short=read(C/'short.lock.json')
    assert short['sha']==sha(C/'short.json') and short['code']==sha(C/'short.py') and short['plan']==sha(C/'text.plan.json')
    actual=read(C/'short.json')
    s=read(C/'short.checked.json')
    for k,record in actual.items():
        assert record['worst']<1e-10
        for name,sc in record['scores'].items():assert judge.metrics(judge.labels(),sc,1e-8)==s[k][name]
    print('PASS graph, anchor map, scores, paired controls, top-2, both receipts, all 264 rows, continuous text and original extra checks')
    if (C/'all.checked.json').exists():
        assert assess.calc('all')==read(C/'all.checked.json')
        for k,rec in actual.items():
            more=read(C/(k+'.proposals.json'))['short']
            for m in rec['scores']:
                assert max(abs(x-y) for a,b in zip(rec['scores'][m],more[m],strict=True)for x,y in zip(a,b,strict=True))<1e-10
        print('PASS continuous states and two forms of query-key contrasts')
    else:print('Continuous model score not sealed. No claim on these scores.')
    diagnostics()
def full():
    jobs=['local_check.py check 1','swap.py check','engine.py check','methods.py check','continuous/short.py check']
    if (C/'all.checked.json').exists():jobs+=['continuous/engine.py check','continuous/propose.py check model']
    if (A/'results.json').exists():jobs+=['binding/engine.py check','binding/estimate.py check','binding/common.py check','binding/common_score.py states']
    jobs_run(jobs)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    assert sys.argv[1:]in ([],['--states'],['--complete'])
    if sys.argv[1:]==['--complete']:
        assert (C/'all.checked.json').exists()and (A/'common.results.json').exists()and (A/'results.json').exists()
    quick()
    if sys.argv[1:]:full()
