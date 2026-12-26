"""Old inputs and synthetic checks only. No evaluation labels."""
import sys,tempfile,shutil,os
from pathlib import Path
from fit_job import *
import soft
import score_ext
import relations_test
import numpy as np

def basic():
    M=[dict(h=h,decisions={'linked':[y,[]]})for h,y in [('1',1),('2',-1),('1',1)]]
    assert soft.select(M,[])[0]==[None,None]
    for scores,expected in [([[0,.3],[1,.4],[2,.4+1e-9]],[None,None]),
                              ([[0,.3],[1,.4],[2,.4+2e-8]],['1',1]),
                              ([[0,.3],[1,.41],[2,0]],['2',-1]),
                              ([[0,.3],[1,.2],[2,.3]],['1',1])]:
        assert soft.select(M,scores)[0]==expected==score_ext.decide(scores,{0,1,2},M)[0]
    relations_test.synthetic()
    for s,targets in [('H1 was supported (0.30). H2 was rejected (0.14).',['1','2']),
                      ('H1 (0.39) was supported, but H2 (0.44) was not.',['1','2']),
                      ('H1 and H2 were supported (0.14, 0.18), respectively.',['1','2']),
                      ('H1 at 0.35. H2 at 0.35. The number is 0.35.',['1','2',None]),
                      ('H1 at 0.35. H2 at 0.79. The number is 0.35.',['1','2','1']),
                      ('H1 was supported.\n0.33 and 0.32.\nH2 was rejected.',[None,None])]:
        _,_,C,M,_,N=relations_test.trial(s)
        z=dict(mentions=M,rows=N,clusters=C)
        rows=list(soft.context(z,s));labels=soft.weak_targets(s,z,rows)
        assert [labels.get(j,('',None))[1]for j in range(len(N))]==targets,(s,labels)
    a=soft.solve(np.array([[1,0],[-.2,1],[1,1]]),np.ones(3))
    assert min(a['coef'])>0 and a['grad']<1e-5
    print('scope, ties, weak targets, ranker OK')

def old():
    z,cache=SOURCES[0]
    texts=[]
    for m in K:
        tk=soft.Tokenizer.from_file(str(folder(m)/'tokenizer.json'));tk.no_padding();tk.no_truncation()
        inputs=read(z/'states.json')['models'][m]['files']
        docs=[];data=[]
        for h in sorted(inputs)[:8]:
            with tempfile.TemporaryDirectory(dir=ROOT)as tmp:
                f=Path(tmp)/h;f.mkdir()
                for name,digest in inputs[h].items():
                    assert sha(cache/m/h/name)==digest
                    os.link(cache/m/h/name,f/name)
                shutil.copyfile(z/'text'/(h+'.txt'),f/'input.txt')
                data.append((h,soft.cases(f,tk,m=='bloom')))
                s,v,_,out=soft.prep(f,tk,m=='bloom')
                docs.append((s,v,out))
        weights=soft.fit(data)
        texts.append((weights['evidence'],weights['methods']['softtext']))
        for s,v,out in docs:
            pred=soft.predict(v,out,weights['methods'])
            import json
            raw=json.loads(json.dumps(pred,allow_nan=False))
            score_ext.B.proposals(raw,s,v['sha'])
            assert not score_ext.audit(raw,s)[1]
        print(m,weights['rules'],weights['pairs'],flush=True)
    assert all(w==texts[0] for w in texts)
if __name__=='__main__':
    basic()
    if sys.argv[1:]==['old']:old()
