"""Linear probes for confirmation, named-source matching and switched-source controls."""
from pathlib import Path
from tempfile import gettempdir
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from binding import generate,fingerprint,SIZES,ORDER
OUT=Path(__file__).resolve().parent
CACHE=Path(gettempdir())/'openo1-evidence-181217'
def rms(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
def ridge(x,y,n,alpha=1.):
    d=x.shape[-1]
    z=x[:n].reshape(-1,d)
    mu=z.mean(0)
    z=z-mu
    scale=np.sqrt(np.mean((z*z).sum(1))).clip(min=1.e-6)
    z=z/scale
    gram=z.T@z
    gram.flat[::d+1]+=alpha
    w=np.linalg.solve(gram,z.T@(y[:n].reshape(-1)*2.-1.).astype(np.float32))/scale
    b=-mu@w
    return x@w+b,w,b

class Data:
    def __init__(self):
        self.rows=generate()
        self.train=SIZES['train']*8
        self.y=np.array([r.y for r in self.rows],dtype=np.int8)
        self.bits=np.array([r.bits for r in self.rows],dtype=np.int8)
        self.idx=np.arange(len(self.y))
        self.selector=np.array([r.selected for r in self.rows])
        self.name=np.array([r.keys.index(r.target) for r in self.rows])
        self.rule=np.array([r.functional() for r in self.rows])
        assert np.all(self.rule==self.selector)
        ranges=np.cumsum([0]+[8*n for n in SIZES.values()])
        self.slices={k:slice(a,b) for k,a,b in zip(SIZES,ranges,ranges[1:]) if k!='train'}
    def metrics(self,hat,source=None,status=None):
        pred=(hat>0).astype(np.int8)
        ok=pred==self.y
        out={}
        for split,s in self.slices.items():
            c=ok[s].reshape(-1,8)
            # Each row has four adjacent counterfactual pairs. The middle two pairs conflict.
            diff=c[:,2:6].reshape(-1,2)
            vals={'answer':float(c.mean()),'conflict':float(diff.mean()),'both_switch':float(diff.all(1).mean()),
                  'all_eight':float(c.all(1).mean()),'consistent':float(c[:,[0,1,6,7]].mean()),
                  'switch_n':len(diff),'switch_hits':int(diff.all(1).sum())}
            if source is not None:
                right=source[s]==self.selector[s]
                vals.update(source=float(right.mean()),evidence_answer=float((right&ok[s]).mean()),
                            both_evidence=float((right&ok[s]).reshape(-1,8)[:,2:6].reshape(-1,2).all(1).mean()))
            if status is not None:
                report=(status[s]>0)==self.bits[s]
                vals.update(report=float(report.mean()),report_both=float(report.all(1).mean()))
            out[split]=vals
        return out
    def via(self,status,source):
        return self.metrics(status[self.idx,source],source,status)
def baseline(ds):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import RidgeClassifier
    clauses=[s for r in ds.rows for s in r.reports]
    v=CountVectorizer(analyzer='char',ngram_range=(1,3),binary=True)
    X=v.fit(clauses[:ds.train*2]).transform(clauses)
    clf=RidgeClassifier(alpha=1.).fit(X[:ds.train*2],ds.bits[:ds.train].flatten())
    s=clf.decision_function(X).reshape(-1,2)
    return {'params':int(X.shape[1]+1),'lexical_rule':ds.via(s,ds.rule),'lexical_name':ds.via(s,ds.name),
            'always_first_true_status':ds.via(ds.bits*2-1,np.zeros_like(ds.selector))}
def run(arch,ds):
    meta=json.loads((OUT/f'bind_{arch}_features.json').read_text(encoding='utf8'))
    assert fingerprint(ds.rows)==meta['data_hash']
    res={}
    for j,l in enumerate(meta['layers']):
        h=np.array(np.load(CACHE/f'bind_{arch}.npy',mmap_mode='r')[j],dtype=np.float32)
        # Each hidden state gets its own L2 normalisation, independent of test-set statistics.
        h=rms(h)
        n=ds.train
        status,w,b=ridge(h[:,3:5],ds.bits,n)
        assert np.isfinite(status).all()
        final,fw,fb=ridge(h[:,5],ds.y,n)
        # End-of-sentence readout vs source-token query against two earlier name keys.
        chosen=((h[:,:2]*h[:,2:3]).sum(-1)).argmax(1)
        slot=h[:,2]
        selected,_,_=ridge(slot,ds.y,n)
        res[str(l)]={'params':int(h.shape[-1]+1),'end':ds.metrics(final),'from_selector':ds.metrics(selected),
                   'cosine':ds.via(status,chosen),'named':ds.via(status,ds.name),'typed_rule':ds.via(status,ds.rule)}
        np.savez(CACHE/f'bind_{arch}_{l}.npz',status=status,w=w,b=b,final=final,fw=fw,fb=fb,cos=chosen)
        vals=res[str(l)]
        print(arch,l,'conflict pair both correct',[(k,round(vals[k]['both']['both_switch'],3)) for k in ('end','cosine','typed_rule')],
             'exclusion',round(vals['named']['other']['both_switch'],3),'explicit',round(vals['typed_rule']['other']['both_switch'],3),flush=True)
        del h
    return res
def main():
    ds=Data()
    res={'data_hash':fingerprint(ds.rows),'groups':SIZES,'alpha':1,'baseline':baseline(ds)}
    with ThreadPoolExecutor(2) as ex:
        todo={a:ex.submit(run,a,ds) for a in ['dec','mac','tiny']}
        for a,v in todo.items():res[a]=v.result()
    (OUT/'binding_results.json').write_text(json.dumps(res,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':
    main()
