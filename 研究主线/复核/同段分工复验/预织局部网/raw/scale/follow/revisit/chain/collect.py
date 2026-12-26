"""Use existing calibrated long reader unchanged. Give only text in a fresh directory."""
from weave import *
sys.path.insert(0,str(L))
import run as lr
cache=lr.ROOT/'follow'/'revisit'
models=('qwen','dec')
def setup():
    plan=read(J/'plan.json')['lock']
    assert plan['pins']==pins() and sha(J/'private.json')==plan['private']
    assert read(L/'short_ok.json')['worker']==read(L/'dev/long_ok.json')['worker']==sha(L/'reader.py')
    assert (L/'reader.py').read_bytes()==lr.blob()
    assert all(plan['models'][m]==lr.MODELS[m]for m in models)
    h=plan['text'];assert sha(J/(h+'.txt'))==h
    return h,plan
def run(tag):
    h,plan=setup()
    assert tag.isalnum()and not (J/'states.json').exists()
    for m in models:
        root=cache/m;root.mkdir(parents=True,exist_ok=True)
        if (root/h).is_dir():lr.verifyone(root/h,m,h,384);continue
        lr.batch('repeat','main',m,root,tag,384,{h:(J/(h+'.txt')).read_bytes().decode()},sha(J/'plan.json'))
    check(True)
def check(write=False):
    h,plan=setup()
    rec={}
    for m in models:
        root=cache/m;logs={};seen=[]
        for f in sorted(root.glob('*.done.json')):
            v=read(f);tag=f.name.split('.')[0]
            assert v['manifest']==sha(J/'plan.json')and v['source']==sha(L/'run.py')and v['reader']==sha(L/'reader.py')
            assert v['pin']==plan['models'][m]and v['inputs']==[h] and v['model']==m and v['chunk']==384
            assert v['init']==sha(root/(tag+'.start.json')) and v['log']==sha(root/(tag+'.log'))
            assert v['before']=={'text/'+h+'.txt':h,'model.json':g.sha_text(json.dumps(v['pin'],ensure_ascii=False,indent=1)),'read.py':v['reader']}
            if not v['rc']:assert v['low']>=1950 and v['peak']<=2450 and v['temp']<86 and v['gpu_min']>=1300 and not v.get('stopped')
            if h in v['receipts']:seen.append(v['receipts'][h])
            logs[f.name]=sha(f)
        assert seen==[sha(root/h/'receipt.json')]
        rep=lr.verifyone(root/h,m,h,384)
        assert rep['size']==plan['tokens'][m]
        rec[m]=dict(receipt=seen[0],logs=logs,files=rep['files'])
    cmp=read(cache/'qwen'/h/'output.json');other=read(cache/'dec'/h/'output.json')
    for k in ('ids','offsets'):assert cmp[k]==other[k]
    x=dict(plan=sha(J/'plan.json'),collector=sha(Path(__file__)),records=rec)
    if write:put(J/'states.json',dict(utc=g.now(),seal=x))
    assert x==read(J/'states.json')['seal']
    print(sha(J/'states.json'))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['check']:check()
    elif len(sys.argv)==3 and sys.argv[1]=='run':run(sys.argv[2])
    else:raise ValueError()
