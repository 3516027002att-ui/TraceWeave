"""Verify every wordpiece length, chunk weight, cosine and repeated text before the new keys are opened."""
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from cohort import HERE,verify,read,sha,dump
def check(folder,source):
    key_dir=Path('D:/model/OpenO1/sentence-transformers/all-MiniLM-L6-v2/1110a243fdf4706b3f48f1d95db1a4f5529b4d41')
    verify(HERE/(folder+'封存.json'))
    src=HERE/(source+'.json')
    local=read(src);work=HERE/folder
    md=read(work/'log.json')
    for key,h in md['sha256'].items():
        path={'pack.json':src,'result.npz':work/'result.npz'}.get(key,key_dir/key)
        assert sha(path)==h
    tok=Tokenizer.from_file(str(key_dir/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    total=0;blocks=0;repeated=0;err=dup=0.
    with np.load(work/'result.npz')as z:
        for code,v in local.items():
            ls=[len(tok.encode(s,add_special_tokens=False).ids)for s in v['p']+v['f']]
            assert ls==md['inputs'][code]
            parts=z[code+'_parts'];start=0;results=[]
            for n in ls:
                w=[min(254,n-k)for k in range(0,n,254)]
                results.append(np.average(parts[start:start+len(w)],axis=0,weights=w))
                start+=len(w)
            total+=sum(ls);blocks+=start
            assert start==len(parts)
            a=np.array(results);n=len(v['p']);x=a[:n];y=a[n:]
            for key,b in [('p',x),('f',y),('cos',(x@y.T)/np.outer(np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1)))]:
                err=max(err,float(abs(b-z[code+'_'+key]).max()))
            m=z[code+'_cos']
            for strings,rows in [(v['p'],m),(v['f'],m.T)]:
                for i,t in enumerate(strings):
                    j=strings.index(t)
                    if i!=j:
                        repeated+=1
                        dup=max(dup,float(np.max(np.abs(rows[i]-rows[j]))))
    assert total==md['tokens']and blocks==md['calls']and err<1e-12
    return dict(tokens=total,blocks=blocks,max_error=err,duplicate_counts=repeated,duplicate_diff=dup)
if __name__=='__main__':
    assert __debug__
    verify(HERE/'输入封存.json')
    z={k:check(k,v)for k,v in [('四窗文字','local33'),('分句文字','clause33')]}
    print(z)
    dump('英文向量核对.json',z,(HERE/'英文向量核对.json').exists())
