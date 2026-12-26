"""Check all delivered numbers, not a sample. The programs share states, not gold."""
import sys,math,itertools
from judge import get,sha,B,put,labels,metrics
def verify():
    p=B/'cross1'
    run=get(p/'run.json')
    rec=get(p/'output/receipt.json')
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert rec['run']==sha(p/'run.json') and rec['source']==sha(p/'cue.py')==run['outputs']['cue.py']
    assert run['files']['cross.txt']==sha(B/'cross.txt') and run['files']['design.md']==sha(B/'design.md')
    assert rec['inputs']==run['inputs'] and rec['unchanged'] and not rec['extra'] and not rec['exit'] and not rec.get('aborted')
    assert not run['exit'] and not run.get('aborted') and not run['extra'] and not run['issue']
    assert rec['output']==sha(p/'output/cues.json')
    assert sha(B/'predictions.json')==get(B/'predictions.lock.json')['output']
    first=get(B/'predictions.json')
    other=get(p/'output/cues.json')
    rows=labels()
    stats={}
    for i,(k,y)in enumerate(zip(['qwen','dec','bloom','smol'],other,strict=True)):
        assert sha(B/(k+'.input.json'))==rec['inputs']['r%d.json'%i]
        assert sha(B/(k+'.states.npz'))==rec['inputs']['v%d.npz'%i]
        assert set(y)==set(first[k]) and len(y)==21
        n=0;max_diff=0;changed=0
        for name,pred in y.items():
            ref=first[k][name]
            assert len(pred)==56
            for a,b in zip(pred,ref,strict=True):
                assert len(a)==6
                for x,z in zip(a,b,strict=True):
                    assert math.isfinite(x)and abs(x-z)<1e-11
                    max_diff=max(max_diff,abs(x-z))
                    n+=1
                for j,h in itertools.combinations(range(6),2):
                    for eps in (1e-8,1e-6):
                        def cmp(v):return int(v[j]>v[h]+eps)-int(v[h]>v[j]+eps)
                        changed+=int(cmp(a)!=cmp(b))
            for eps in (1e-8,1e-6):assert metrics(rows,pred,eps)==metrics(rows,ref,eps)
        assert n==7056 and not changed
        stats[k]=dict(scores=n,max_diff=max_diff,comparisons=n*5,changes=changed)
    return dict(files={name:sha(B/name)for name in ['predictions.lock.json','results.lock.json','cross1/run.json','cross1/output/receipt.json','compare.py']},
        scores=sum(c['scores']for c in stats.values()),max_diff=max(r['max_diff']for r in stats.values()),stats=stats)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    report=verify()
    f=B/'cross_checked.json'
    if sys.argv[1]=='write':put(f,report)
    assert get(f)==report
    print(report)
