"""Second path through recovery receipts. Works with the anonymous inputs only."""
from pathlib import Path
from cohort import HERE as H, read,sha,verify,dump
import sys,re
def stage(moved):
    kind='移位前向'if moved else '词片前向'
    run='移位续接'if moved else '原位续接'
    middle='移位续算'if moved else '原位续算'
    verify(H/(middle+'-中止.json'))
    partial=read(H/middle/'logged.json')
    verify(H/'续算登记.json')
    verify(H/(run+'前.json'))
    verify(H/(kind+'-中止.json'))
    verify(H/(run+'封存.json'))
    priorpath=H/(kind+'-可用.json')
    old=read(priorpath)
    base=H/run
    fail=read(H/kind/'guard.json')
    assert fail['exit']!=0 and fail.get('reason')=='reserve' and fail['min_mib']<2700
    assert sha(H/kind/'guard.json')==old['hashes']['guard.json']
    assert sha(base/'recover.py')==sha(H/'recover.py')
    assert sha(base/'prior.json')==sha(priorpath)
    for name in ['pack.json','runner.py','pool.py','four_readers.py','emit.py']+(['tail.py']if moved else []):
        assert sha(base/name)==old['hashes'][name],name
    meta=read(base/'qwen.json')
    ctrl=read(base/'guard.json')
    rec=read(base/'recovery.json')
    session=read(base/'run.json')
    assert session['exit']==ctrl['exit']==0 and 'reason'not in ctrl and session['spec_sha256']==sha(H/(run+'.txt'))
    assert (session['provider'],session['endpoint'],session['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert sha(base/'qwen-h0.bin')==old['hashes']['qwen-h0.bin']
    if not moved:assert sha(base/'qwen-h12.bin')==old['hashes']['qwen-h12.bin']
    else:assert sha(base/'move.json')==old['hashes']['move.json']
    batches=meta['batches'];lens=meta['lengths']
    totals=[];n=0
    for b in batches:
        totals.append(sum(lens[n:n+b]));n+=b
    assert [[b,t]for b,t in zip(batches,totals)]==old['batches']
    assert len(rec['stages'])==(12 if moved else 24)
    assert rec['audit']==([]if moved else [0,30,60])
    upstream=old['hashes']['qwen-h0.bin']
    costs={};logged=[]
    for i,s in enumerate(rec['stages'],1):
        record=s['spec']
        ids=rec['audit']if not moved and 2<=i<=12 else list(range(len(batches)))
        if not moved and i==13:upstream=old['hashes']['qwen-h12.bin']
        assert record['source']==upstream and record['ids']==ids
        assert record['depth']==i and record['prior']==sha(priorpath) and record['recovery']==sha(H/'recover.py')
        assert record['weight']in meta['hashes'].values()
        assert record['expected']==sum(totals[j]for j in ids)*4096
        assert s['method']==('existing' if i<=partial['complete'] else 'computed')
        if s['method']=='existing':assert read(H/middle/'layers'/('b%02d.json'%i))==read(base/'layers'/('b%02d.json'%i))
        if s['method']=='computed':
            logged.extend((i,len(rec['stages']),j+1,len(batches))for j in ids)
        assert re.fullmatch('[a-f0-9]{64}',s['output'])
        assert {k:v for k,v in s.items()if k!='method'}==read(base/'layers'/('b%02d.json'%i))
        if moved and i==12:assert s['output']==sha(base/'qwen-h12.bin')
        upstream=s['output']
        costs[i]=(len(ids),record['expected']//4096,s['method'])
    lines=(base/'stdout.txt').read_text(encoding='utf8')
    assert [tuple(map(int,t))for t in re.findall(r'^layer (\d+)/(\d+) batch (\d+)/(\d+) ',lines,re.M)]==logged
    done=sum(n for k,n,source in costs.values() if source=='computed')
    assert sum(n for k,n,source in costs.values() if source=='existing')==partial['complete_token_blocks']
    prior_n=old['complete']*sum(totals)+sum(totals[:old['partial']])
    before=partial['complete_token_blocks']+partial['interrupted_token_blocks']
    result=dict(kind=kind,prior_seconds=fail['seconds'],recovery_seconds=ctrl['seconds'],
        first_recovery=partial,total_guard_seconds=fail['seconds']+partial['seconds']+ctrl['seconds'],total_logged=prior_n+before+done,
        prior_token_blocks_logged=prior_n,current_token_blocks_logged=done,required=sum(totals)*len(rec['stages']),layers=costs)
    print(kind,prior_n,before,done,result['required'],ctrl['min_mib'],ctrl['peak_mib'])
    result['layers']={str(i):list(row)for i,row in costs.items()}
    dump(run+'检验.json',result,(H/(run+'检验.json')).exists())
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['原位'],['移位'])
    stage(sys.argv[1]=='移位')
