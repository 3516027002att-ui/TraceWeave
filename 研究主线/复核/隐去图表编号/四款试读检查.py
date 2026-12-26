"""Check all first-batch entries and single-item replication, without reading article labels."""
from structure import *
import numpy as np
import sys
from tokenizers import Tokenizer
sys.path.insert(0,str(HERE.parent))
import four_readers as base
def check():
    verify(HERE/'小批失败封存.json');verify(HERE/'小批再读封存.json')
    verify(HERE/'小批再读前.json')
    a=read(HERE/'小批试读/report.json');b=read(HERE/'小批再读/report.json')
    assert len(a['events'])==5 and all(t[2]==0 for t in a['events'][:4]) and a['events'][4][2]!=0
    assert len(b['events'])==4 and all(t[2]==0 for t in b['events'])
    ans={}
    all_text=[s for doc in read(HERE/'pack.json').values()for seq in doc.values()for s in seq]
    assert len(all_text)==648
    for k in ['qwen','dec','bloom','smol']:
        d=HERE/'小批再读'
        root=(Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1'))/base.FOLDERS[k]
        tok=Tokenizer.from_file(str(root/'tokenizer.json'));tok.no_padding();tok.no_truncation()
        nums=[len(tok.encode(s,add_special_tokens=False).ids)for s in all_text]
        log=(HERE/'小批试读'/('dry-'+k+'.log')).read_text('utf8')
        assert ('tokens=%d entries=648'%sum(nums)) in log
        r=read(d/(k+'-sample.json'))
        j=next(i for i in range(len(nums)) if sum(nums[:i+1])>1536)
        assert r['lengths']==nums[:j] and r['batches']==[j]
        assert r['arrays']==sha(d/(k+'-sample.npz')) and r['key']==k
        for p in (HERE/'pack.json',HERE/'runner.py',HERE.parent/'four_readers.py',root/'config.json',root/'tokenizer.json'):
            assert sha(p)==r['hashes'][p.name]
        assert base.HASH[k] in r['hashes'].values()
        out={'n':j,'all':sum(nums),'peak':r['peak_mib'],'seconds':r['seconds'],'rel':{},'max':{}}
        with np.load(d/(k+'-sample.npz'))as batch,np.load(d/(k+'-sample-single.npz'))as one:
            layers=(0,1,16,32) if k=='smol' else (0,1,12,24)
            assert set(batch.files)==set(one.files)=={p+str(l) for p in 'ml' for l in layers}
            for h in batch.files:
                x=batch[h];y=one[h]
                assert x.shape==(j,960 if k=='smol' else 1024) and y.shape==(1,x.shape[1])
                assert np.isfinite(x).all() and np.isfinite(y).all()
                u=x[0].astype(float);v=y[0].astype(float)
                out['max'][h]=float(abs(u-v).max())
                out['rel'][h]=float(np.linalg.norm(u-v)/np.linalg.norm(v))
                if h[1:]=='0':assert np.array_equal(u,v)
                assert out['rel'][h]<1e-4, (h,out)
        ans[k]=out
        print(k,j,out['all'],max(out['rel'].values()))
    return ans
if __name__=='__main__':cli(check)
