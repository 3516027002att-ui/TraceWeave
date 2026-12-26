"""只核可见输入、词片、检索分数和封存，绝不读隐藏指向。"""
from pathlib import Path
from collections import Counter
import os,sys,json,math,re,hashlib
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from tokenizers import Tokenizer
from pack import material
HERE=Path(__file__).resolve().parent
def sha(p):
    with open(p,'rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def verify(path):
    for k,t in read(path)['files'].items():assert sha(k)==t,k
def cos(a,b):
    n=np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    return np.divide(a@b.T,n,out=np.zeros_like(n),where=n>0)
def vote(a):
    return 1/(12+(a.ravel()[:,None]>=a.ravel()[None,:]-1e-8).sum(0).reshape(a.shape))
def compare(matrix,key,t,report):
    v=matrix[key]
    assert t.shape==v.shape and v.dtype==np.float64 and np.isfinite(v).all(),key
    err=float(np.abs(t-v).max())
    assert err<2e-10,(key,err)
    if not key.endswith('_Trace'):assert np.array_equal(vote(v),vote(t)),key
    report['matrices']+=1
    report['cells']+=v.size
    report['maxerr']=max(report['maxerr'],err)
def trace(t):
    parts=[(4,r'\b(in|from|see|to|of|as|and|the)\s*[,.;:)]'),(3,r'^(shows?|presents?|illustrates?|indicates?|depicts?|reports?|summari[zs]es?)\b'),(2,r'\b(shown|displayed|presented|summari[zs]ed|listed|illustrated|plotted|depicted|reported|results|columns?|panels?)\b')]
    return sum(v for v,k in parts if re.search(k,t,re.I))+min(len(t),1000)/1000
def check_text(data,d):
    meta=read('英文向量/log.json')
    home=Path('D:/model/OpenO1/sentence-transformers/all-MiniLM-L6-v2/1110a243fdf4706b3f48f1d95db1a4f5529b4d41')
    for key,digest in meta['sha256'].items():
        loc={'result.npz':Path('英文向量/result.npz'),'pack.json':Path('pack.json')}.get(key,home/key)
        assert sha(loc)==digest
    tokenizer=Tokenizer.from_file(str(home/'tokenizer.json'));tokenizer.no_truncation();tokenizer.no_padding()
    d.update(pieces=0,blocks=0,split=0,max_length=0)
    with np.load('英文向量/result.npz')as mini,np.load('文字排序/text.npz')as result:
        for k,item in data.items():
            alltxt=item['p']+item['f']
            lens=[len(tokenizer.encode(t,add_special_tokens=False).ids) for t in alltxt]
            assert lens==meta['inputs'][k] and min(lens)>0
            d['pieces']+=sum(lens)
            d['max_length']=max(d['max_length'],max(lens))
            vec=mini[k+'_parts'];i=0;out=[]
            for n in lens:
                weights=[min(254,n-x) for x in range(0,n,254)]
                out.append(np.average(vec[i:i+len(weights)],weights=weights,axis=0))
                i+=len(weights)
                d['split']+=int(n>254)
            d['blocks']+=i
            assert vec.shape==(i,384)
            p,f=np.array(out[:24]),np.array(out[24:])
            for name,arr in [('p',p),('f',f),('cos',cos(p,f))]:
                assert np.allclose(arr,mini[k+'_'+name],rtol=0,atol=1e-12)
            lex=[Counter(re.findall('[a-z0-9]+',t.lower())) for t in alltxt]
            tri=[Counter(zip(t,t[1:],t[2:])) for t in map(str.lower,alltxt)]
            def counts(ls):
                terms=sorted(set().union(*(q.keys() for q in ls)))
                return np.array([[c[word] for word in terms]for c in ls],dtype=float)
            x=counts(lex)
            def bow(n):
                lib=x[:n];s=lib.sum(axis=1,keepdims=True)
                weighted=2.2*lib/(lib+.3+.9*s/s.mean())
                return (weighted[:24]*np.log((n+1)/(.5+(lib>0).sum(0)))) @ (x[24:] if n==24 else weighted[24:]).T
            z=counts(tri)
            arrs={'Sym':bow(len(x)),'BM':bow(24),'Chr':cos(z[:24],z[24:]),'Mini':cos(p,f)}
            arrs['T']=sum(vote(arrs[m])for m in ('Sym','BM','Chr','Mini'))
            arrs['Trace']=np.array([trace(t) for t in alltxt[:24]])[:,None]*np.ones((1,len(f)))
            for name,v in arrs.items():compare(result,k+'_'+name,v,d)
        assert d['matrices']==len(result.files) and len(mini.files)==4*len(data)
    assert d['pieces']==meta['tokens'] and d['blocks']==meta['calls']
def main():
    assert __debug__
    verify('匿名整包.json');verify('文字排序封存.json')
    data=material()
    assert data==read('pack.json') and list(data)==list(read('pack.json'))
    log=read('文字排序/text.json')
    assert log['input_sha256']=={'pack.json':sha('pack.json'),'mini.npz':sha('英文向量/result.npz')}
    assert log['output_sha256']=={'text.npz':sha('文字排序/text.npz')}
    report={'matrices':0,'cells':0,'maxerr':0}
    check_text(data,report)
    print(report)
    if len(sys.argv)>1:
        with open(sys.argv[1],'x',encoding='utf8') as f:json.dump(report,f,indent=2)
if __name__=='__main__':main()
