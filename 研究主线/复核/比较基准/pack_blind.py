"""Export only centered, individually permuted training Gram matrices."""
from pathlib import Path
import json,numpy as np,random,re,sys,hashlib
from collections import Counter
HERE=Path(__file__).resolve().parent
def get(f):return json.loads((HERE/f).read_bytes())
def verify(f):
    for p,h in get(f)['files'].items():
        with (HERE/p).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==h,p
def word(t):return Counter(re.findall('[a-z]+',t.lower()))
def trig(t):return Counter(t[i:i+3].lower() for i in range(len(t)-2))
def count(rows,fn):
    vals=[fn(row['body']) for row in rows]
    voc=sorted(set().union(*vals[:16]))
    return np.array([[c[w] for w in voc] for c in vals],dtype=float)
def features():
    rows=get('inputs.json')[:16]
    for name,fn in [('word',word),('trig',trig)]:yield name,count(rows,fn)
    for k in ['qwen','bloom','dec','smol']:
        base=HERE/'执行'/k
        a=np.array([r['difference'] for j in range(4) for r in get(base/f'{j:03}.json')['answers']]).reshape(16,8)
        yield k+'/score8',a
        yield k+'/score4',a[:,::2]-a[:,1::2]
        for layer in (['0','1','16','32'] if k=='smol' else ['0','1','12','24']):
            parts=[]
            for j in range(4):
                with np.load(base/f'{j:03}.npz',allow_pickle=False) as f:parts.append(f[layer].reshape(4,9,-1))
            h=np.vstack(parts).astype(float)
            yield k+'/body.'+layer,h[:,0]
            yield k+'/all.'+layer,h[:,1:].reshape(16,-1)
            yield k+'/delta.'+layer,(h[:,1::2]-h[:,2::2]).reshape(16,-1)
def pack():
    verify('运行前.json');verify('执行封存.json')
    rng=random.Random(2026122216);out={};keys={}
    for name,h in features():
        i=rng.randbytes(8).hex();per=rng.sample(range(16),16)
        u=h[per]-h.mean(axis=0);assert i not in out and u.shape[0]==16 and np.isfinite(u).all()
        out[i]=(u@u.T).tolist();keys[i]=[name,per]
    assert len(out)==58
    for name,data in [('packed',out),('key',keys)]:
        p=HERE/(name+'.json')
        if '--create' in sys.argv:
            with p.open('x',encoding='utf8') as f:json.dump(data,f,sort_keys=True,allow_nan=False)
        assert get(p)==data
    print(len(out))
if __name__=='__main__':
    assert __debug__
    pack()
