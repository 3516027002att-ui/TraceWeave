"""Check stopped recovery logs. Copy only receipts. Stage an offline retry from complete layers."""
from pathlib import Path
import json,hashlib,re,sys,shutil,datetime as dt

H=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def lock(p,rows):
    paths={f.relative_to(H).as_posix():digest(f)for f in sorted(rows)}
    if p.exists():assert read(p)['files']==paths,p
    else:
        with p.open('x',encoding='utf8')as f:json.dump(dict(when=dt.datetime.now(dt.timezone.utc).isoformat(),files=paths),f,ensure_ascii=False,indent=2)
def copy(p,q):
    if q.exists():assert digest(p)==digest(q),q
    else:
        q.parent.mkdir(exist_ok=True,parents=True)
        with p.open('rb') as f,q.open('xb')as g:shutil.copyfileobj(f,g,2**18)
        assert digest(p)==digest(q),q
def validate_provider(record):
    assert (record['provider'],record['endpoint'],record['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
def batches(folder):
    rows=[tuple(map(int,t))for t in re.findall(r'^layer (\d+)/(\d+) batch (\d+)/(\d+) ',(folder/'stdout.txt').read_text(encoding='utf8'),re.M)]
    return rows
def files(moved):
    return ['pack.json','runner.py','pool.py','four_readers.py','emit.py','guard.py','guard_recover.py','recover.py','prior.json']+(['tail.py']if moved else [])
def stopped(tag,location):
    moved=tag=='移位'
    run=tag+'续算'; out=H/run
    prior=H/(('移位'if moved else '词片')+'前向-可用.json')
    data=read(prior)
    for name in files(moved)+['guard.json','stdout.txt','error.txt']:
        copy(location/name,out/name)
    rec=read(out/'run.json');validate_provider(rec)
    guard=read(out/'guard.json')
    assert rec['exit']==0 and guard['exit']!=0 and guard['reason']=='reserve' and guard['min_mib']<2700
    assert rec['spec_sha256']==digest(H/(run+'.txt'))
    assert digest(out/'prior.json')==digest(prior)
    assert digest(out/'recover.py')==read(H/'续算登记.json')['files']['recover.py']
    for name in files(moved):
        if name in data['hashes'] and name!='guard.py':assert digest(out/name)==data['hashes'][name]
    n=12 if moved else 24
    upstream=data['hashes']['qwen-h0.bin']
    logged=batches(out);expected=[];cnt=0;done=0
    lengths=[v for _,v in data['batches']]
    for i in range(1,n+1):
        ids=[0,30,60] if 2<=i<=12 and not moved else list(range(61))
        if i==13:upstream=data['hashes']['qwen-h12.bin']
        row='layers/b%02d.json'%i
        if not (location/row).exists():
            rem=logged[len(expected):]
            assert len(rem)<=len(ids) and rem==[(i,n,k+1,61)for k in ids[:len(rem)]]
            break
        copy(location/row,out/row)
        spec=read(out/row)
        size=4096*sum(lengths[j]for j in ids)
        assert spec['spec']==dict(depth=i,ids=ids,expected=size,source=upstream,
            recovery=digest(H/'recover.py'),prior=digest(prior),weight=read(out/'layers/b01.json')['spec']['weight'])
        upstream=spec['output']
        expected.extend((i,n,j+1,61) for j in ids)
        done+=size//4096;cnt+=1
    assert logged[:len(expected)]==expected
    assert (cnt,len(logged)-len(expected))==((4,29)if moved else (17,53))
    report=dict(complete=cnt,partial=len(logged)-len(expected),complete_token_blocks=done,
        interrupted_token_blocks=sum(lengths[t[2]-1]for t in logged[len(expected):]),seconds=guard['seconds'])
    f=out/'logged.json'
    if f.exists():assert read(f)==report
    else:
        with f.open('x',encoding='utf8')as g:json.dump(report,g,indent=2)
    lock(H/(run+'-中止.json'),[x for x in out.rglob('*')if x.is_file()])
    print(run,report)
def prepare(tag,source,dest):
    moved=tag=='移位'
    run=tag+'续算';out=H/run
    for rel,h in read(H/(run+'-中止.json'))['files'].items():assert digest(H/rel)==h
    prior=read(out/'prior.json')
    assert not dest.exists()
    for name in files(moved):copy(out/name,dest/name)
    for layer in [0] if moved else [0,12]:
        name='prior%d.bin'%layer
        assert digest(source/name)==prior['hashes']['qwen-h%d.bin'%layer]
        copy(source/name,dest/name)
    for flag in sorted((out/'layers').glob('b*.json')):
        rel=flag.relative_to(out);record=read(flag)
        binary=(source/rel).with_suffix('.bin')
        assert binary.stat().st_size==record['spec']['expected'] and digest(binary)==record['output'],rel
        copy(binary,(dest/rel).with_suffix('.bin'))
        copy(flag,dest/rel)
    print('Checked',tag,len(list((dest/'layers').glob('b*.json'))))
def collect(tag,source):
    run=tag+'续接';out=H/run
    for name in files(tag=='移位')+['guard.json','stdout.txt','error.txt','qwen.json','qwen.npz','qwen-pool.json','qwen-pool.npz','qwen-h0.bin','qwen-h12.bin','tap.json','recovery.json']+(['move.json']if tag=='移位'else[]):
        copy(source/name,out/name)
    for flag in (source/'layers').glob('b*.json'):
        copy(flag,out/'layers'/flag.name)
    assert read(out/'guard.json')['exit']==read(out/'run.json')['exit']==0
    lock(H/(run+'封存.json'),[x for x in out.rglob('*')if x.is_file()])
if __name__=='__main__':
    assert __debug__ and sys.argv[2]in ('原位','移位')
    {'stopped':stopped,'prepare':prepare,'collect':collect}[sys.argv[1]](sys.argv[2],*map(Path,sys.argv[3:]))
