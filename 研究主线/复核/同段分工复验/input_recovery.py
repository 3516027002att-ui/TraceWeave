"""Validate the prior receipts and complete layer exports without touching assignments."""
from pathlib import Path
import os,sys,re,hashlib,json
root=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb')as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def audit(tag,original):
    move=tag=='移位前向'
    for rel,h in read(root/(tag+'-中止.json'))['files'].items():assert digest(root/rel)==h
    for m in ['输入封存.json','词片读出实现封存.json']+(['移位登记.json']if move else []):
        for rel,h in read(root/m)['files'].items():assert digest(root/rel)==h,rel
    group=root/tag
    names={'runner.py':root/('runner12.py'if move else'runner.py'),'four_readers.py':root.parent/'four_readers.py',
        'pool.py':root.parent/'一段里的不同用处'/'pool.py','pack.json':root/'qwenpack.json',
        'emit.py':root/'词片读出实现'/'emit.py','guard.py':root/('guard12.py'if move else'guard.py'),
        'stdout.txt':group/'stdout.txt','error.txt':group/'error.txt','guard.json':group/'guard.json'}
    if move:names['tail.py']=root/'tail.py'
    for name,p in names.items():assert digest(p)==digest(original/name),name
    assert (original/'error.txt').stat().st_size==0
    log=(original/'stdout.txt').read_text(encoding='utf8').splitlines()
    assert log[0]=='index 793 2933 84972 51'
    batches=[]
    for j,line in enumerate(log[1:]):
        i,n,ntok=map(int,re.match(r'^batch (\d+)/61 entries=(\d+) tokens=(\d+) ',line).groups())
        assert i==j%61+1
        if j<61:batches.append([n,ntok])
        else:assert batches[i-1]==[n,ntok]
    assert [sum(q[k]for q in batches)for k in (0,1)]==[793,84972]
    complete,partial=divmod(len(log)-1,61)
    assert (complete,partial)==((8,11)if move else (20,16))
    ctrl=read(group/'guard.json')
    assert ctrl['reason']=='reserve' and ctrl['exit']==1
    run=read(group/'run.json')
    assert run['exit']==0 and run['spec_sha256']==digest(root/(tag+'.txt'))
    assert run['provider']=='opencode-free'and run['endpoint']=='https://opencode.ai/inference/go/v1'and run['model']=='deepseek-v4.1-flash'
    for layer in [0,12]:
        name='qwen-h%d.bin'%layer
        assert (original/name).stat().st_size==(84972*4096 if layer<=complete else 0)
        if layer<=complete:names[name]=original/name
    if move:names['move.json']=original/'move.json'
    obj=dict(kind=tag,batches=batches,complete=complete,partial=partial,hashes={n:digest(p)for n,p in names.items()})
    dest=root/(tag+'-可用.json')
    if dest.exists():assert obj==read(dest)
    else:
        with dest.open('x',encoding='utf8')as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    print(tag,complete,partial,obj['hashes']['qwen-h0.bin'])
if __name__=='__main__':
    assert __debug__
    source=Path(sys.argv[1])
    for tag,name in [('词片前向','newqwen23'),('移位前向','newtail23')]:audit(tag,source/name)
