"""External code, shared native offsets. Fully reproduce per-window canonical SHA."""
from origin_blind import *
def check(write):
    root=B/'origin_cross1'
    job=read(root/'run.json');rc=read(root/'output/receipt.json')
    assert job['provider']=='opencode-free' and job['model']=='deepseek-v4.1-flash' and job['endpoint']=='https://opencode.ai/inference/go/v1'
    assert job['exit']==0 and not job.get('aborted') and not job.get('issue')
    assert job['files']['origin_cross.txt']==sha(B/'origin_cross.txt') and job['files']['origin_detail.md']==sha(B/'origin_detail.md')
    assert not rc['exit'] and not rc['extra']and rc['unchanged']and not rc.get('aborted')
    assert rc['run']==sha(root/'run.json') and rc['source']==sha(root/'cue.py')==job['outputs']['cue.py']
    assert rc['launcher']==job['files']['cue_job.py']
    assert rc['output']==sha(root/'output/cues.json')
    q=read(root/'output/cues.json');actual={}
    paths=sorted((B/'new/text').glob('*.txt'))
    assert len(q)==4*len(paths)==632 and len(rc['inputs'])==790
    for j,p in enumerate(paths):
        assert sha(p)==p.stem==rc['inputs'][f'u{j}.txt']
    for i,m in enumerate(K):
        f=P/m/'done.json';rows=read(f)
        assert rows['model']==m and rows['program']==sha(B/'origin_blind.py')
        assert len(rows['results'])==len(paths)
        for j,p in enumerate(paths):
            item=rows['results'][p.stem]
            assert sha(B/'runs_new'/m/p.stem/'output.json')==rc['inputs'][f'o{4*j+i}.json']
            assert sha(P/m/(p.stem+'.json.gz'))==item[0] and q[4*j+i]==item[1]
        actual[m]=dict(sha=sha(f),n=len(paths),positions=sum(v[0]for v in q[i::4]),offers=sum(v[1]for v in q[i::4]))
    pin=dict(code=sha(Path(__file__)),worker=rc['source'],receipt=sha(root/'output/receipt.json'),diagnostic=job['diagnostics'],details=actual,n=len(q),
             positions=sum(v[0]for v in q),offers=sum(v[1]for v in q))
    if write:put(P/'cross.json',pin)
    assert read(P/'cross.json')==pin
    print(pin)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    check(sys.argv[1]=='write')
