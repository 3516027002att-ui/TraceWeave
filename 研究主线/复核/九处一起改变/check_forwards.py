"""Direct re-tokenisation and tree check. Does not load model weights or rerun inference."""
from pathlib import Path
import sys,os,json,hashlib,math
from collections import Counter
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'同一个数的不同用途'
sys.path.insert(0,str(HERE.parent))
from four_readers import FOLDERS,HASH
def load(path):return json.loads(Path(path).read_bytes())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    if Path(path).exists():assert load(path)==data,path
    else:
        with Path(path).open('x',encoding='utf8')as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)
def checkhash(path):
    for p,h in load(path)['files'].items():assert sha(Path(path).parent/p)==h,p
def base(k,old=False):
    return (OLD/'执行' if old else HERE/('执行'if k in ['qwen','dec']else '补跑'))/k
def batch(k,x):
    folder,idx=x.split('/')
    assert folder in ['old','new']
    return base(k,folder=='old')/idx
def token_check(tokenizer,lines,z):
    external={};refs=[];nodes=[];ids=[];cache={}
    for rec in lines:
        txt,a,b=rec[-3:]
        if txt not in cache:
            code=tokenizer.encode(txt,add_special_tokens=False)
            assert tokenizer.decode(code.ids,skip_special_tokens=False)==txt
            cache[txt]=code.ids,code.offsets
        tokens,offsets=cache[txt]
        low,high=[next(j for j,(l,h) in enumerate(offsets) if l<=c<h)for c in (a,b-1)]
        high+=1
        refs.append([low,high,len(ids),len(ids)+high-low])
        prev=None
        for j,n in enumerate(tokens[:high]):
            prev=external.setdefault((prev,n),len(external))
            if j>=low:ids.append(n);nodes.append(prev)
    assert len(external)==z['count']and ids==z['ids']and nodes==z['obs']and refs==z['refs']
    assert len(refs)==81 and len(ids)==len(z['lp']) and all(math.isfinite(x)for x in z['lp'])
def run(keys,full):
    assert __debug__
    for key in keys:
        o=load(HERE/'meta.json')
        home=(Path.home()/'.cache/huggingface/hub' if key=='dec'else Path('D:/model/OpenO1'))/FOLDERS[key]
        cfg=sha(home/'config.json');raw=home/'tokenizer.json';th=sha(raw)
        tok=Tokenizer.from_file(str(raw));tok.no_padding();tok.no_truncation()
        seen={};counts=Counter();peak=0;low=1e5;wall=0;files={}
        for old in [False,True]:
            where=OLD if old else HERE
            script=sha(where/'runner.py');input_hash=sha(where/'cases.json')
            core=sha(HERE.parent/'four_readers.py')
            data=load(where/'cases.json')
            for i in (range(19,38) if old else range(48)):
                g=f'{i:03}';path=base(key,old)/g;npz=path.with_suffix('.npz');meta=path.with_suffix('.json')
                z=load(meta);addr=('old/'if old else 'new/')+g
                for field,val in dict(input=input_hash,key=key,g=g,core=core,script=script,tokenizer=th,revision=FOLDERS[key],config=cfg,weight=HASH[key],arrays=sha(npz)).items():
                    assert z[field]==val,(field,addr,z[field],val)
                assert z['layers']==([0,1,16,32]if key=='smol'else[0,1,12,24])
                token_check(tok,data[g],z)
                with np.load(npz)as a:
                    assert set(a.files)==set(map(str,z['layers']))
                    for tag in a.files:
                        m=a[tag];assert np.isfinite(m).all() and m.shape==(len(z['lp']),960 if key=='smol'else 1024)
                seen[addr]=z
                files[addr]=[sha(meta),z['arrays']]
                if not old:
                    counts['batches']+=1;counts['nodes']+=z['count'];counts['observations']+=len(z['lp'])
                    low=min(low,z['min_free']);peak=max(peak,z['peak']);wall+=z['seconds']
            del data
        assert len(o['files'])==55 and set(sum(o['files'],[]))==set(seen)
        for G in o['files']:
            if len(G)==1:continue
            a,b=G
            for tag in ('ids','obs','lp','refs'):assert seen[a][tag]==seen[b][tag]
            with np.load(batch(key,a).with_suffix('.npz'))as x,np.load(batch(key,b).with_suffix('.npz'))as y:
                for layer in x.files:assert np.array_equal(x[layer],y[layer])
            counts['equal_pairs']+=1
        assert counts['equal_pairs']==12
        summary=dict(counts=counts,peak=peak,min_free=low,seconds=wall)
        print(key,summary,flush=True)
        if full:save(HERE/f'{key}-批次核对.json',dict(summary=summary,files=files))
if __name__=='__main__':
    run(sys.argv[1:]or ['qwen','dec','bloom','smol'],True)
