"""Check the full-score array, including equality and the effect on all within-row orders."""
from verify_pool import *
def run():
    pack,local=doc_input()
    for m in ('相同输入前','相同输入封存','局部留空登记'):verify(HERE/(m+'.json'))
    d=read('相同输入/delta.json')
    totals=Counter();high=0;hits=[]
    with np.load('相同输入/fixed.npz')as new,np.load('逐处排序续/scores.npz')as old:
        assert set(d)==set(new.files)==set(old.files)
        for k,r in d.items():
            doc,v,method=k.split('_')
            f=pack[doc]['f'];indices=[f.index(s) for s in f]
            x=old[k];y=new[k]
            z=x[:,indices]
            if v=='a':
                i=0
                for s in pack[doc]['p']:
                    n=s.count(MARK);z[i:i+n]=z[i].copy();i+=n
                assert i==len(x)
            assert y.shape==z.shape and np.array_equal(y,z)
            case=(x!=y);maximum=float(abs(x-y).max());high=max(maximum,high)
            assert maximum<=1e-12
            if method.startswith('T'):assert not case.any()
            changed=np.flatnonzero((np.argsort(-x,kind='stable')!=np.argsort(-y,kind='stable')).any(1)).tolist()
            info=dict(changed_cells=int(case.sum()),max_abs_diff=maximum,sort_changed_rows=len(changed))
            assert r==info
            if changed:hits.append([k,changed])
            totals['changed_cells']+=info['changed_cells']
            totals['changed_rankings']+=len(changed)
            totals['changed_first']+=int((x.argmax(1)!=y.argmax(1)).sum())
            totals['changed_matrices']+=int(bool(maximum))
    print(totals,high)
    save('同分核对.json',dict(total=totals,maxdiff=high,which=hits))
if __name__=='__main__':
    assert __debug__
    run()
