"""Train soft readouts solely on four old raw-text caches. No labels or reference files."""
import sys
from pathlib import Path
E = Path(__file__).resolve().parent
sys.path.insert(0,str(E.parent))
import isolated as I
from isolated import X,S,G,K,MODELS,folder,read,sha,put,ROOT,now
CACHE = ROOT/'external'/'fit'
SOURCES=[(G/'dev',ROOT.parent/'decisions/runs_dev'),(G/'test',ROOT.parent/'decisions/runs_test'),
         (X/'joint',ROOT/'sentences/runs_joint'),(X/'extra/joint',ROOT/'extra/sentences/runs_joint')]
CODE={'soft.py':E/'soft.py','relations.py':X/'relations.py','frames.py':G/'frames.py','propose.py':G/'propose.py'}

def pins():
    files=[*CODE.values(),Path(__file__),E/'soft.md',E/'soft_test.py',E/'design.md',E/'sample.md',E/'lock.json',
        X/'isolated.py',X/'observations.py',X/'graphs.py',S/'pool.py',S/'corpus.py',S/'record.py',
        *[z/'states.json' for z,_ in SOURCES]]
    return dict(files={p.relative_to(S).as_posix():sha(p) for p in files},models=MODELS)

def params(m):
    assert m in K and pins()==read(E/'fit_lock.json')['pins']
    token=folder(m)/'tokenizer.json'
    assert sha(token)==MODELS[m]['tokenizer']
    files={}; counts=[]
    for z,cache in SOURCES:
        state=read(z/'states.json')
        assert all(sha(S/k)==h for k,h in state['pins'].items())
        items=state['models'][m]['files']
        counts.append(len(items))
        for h,v in items.items():
            assert set(v)=={'observations.npz','output.json'}
            key='data/'+h+'/'
            assert key+'input.txt' not in files
            files[key+'input.txt']=(z/'text'/(h+'.txt'),h)
            for n,b in v.items():files[key+n]=(cache/m/h/n,b)
    assert counts==[48,104,32,40]
    return (CODE,{'tokenizer.json':token},files,'soft.py',['fit','bloom' if m=='bloom' else 'standard'],
            {'weights.json'},dict(model=m,lock=sha(E/'fit_lock.json')))

def verify(m,full=False):
    out=E/'fit'/m
    code,inp,files,main,args,expected,pin=setup=params(m)
    if full:
        dest=I.verify(out,*setup)
    else:
        seal=read(out/'seal.json')
        dest=out/seal['tag']
        d=read(dest/'done.json');s=read(dest/'start.json')
        assert sha(dest/'done.json')==seal['receipt'] and sha(dest/'start.json')==d['start']
        assert sha(dest/'run.log')==d['log'] and not d['stop'] and not d['rc']
        assert d['outputs']=={'weights.json':sha(dest/'weights.json')} and s['pin']==pin
        assert s['args']==args and s['entry']==main
        assert s['inputs']=={**{k:sha(f)for k,f in {**code,**inp}.items()},**{k:v for k,(f,v)in files.items()}}
    f=dest/'weights.json'
    z=read(f)
    assert z['training']=={k:sha(p)for k,p in {**code,**inp}.items()}
    assert z['inputs']==sorted({n.split('/')[1] for n in files})
    assert z['examples']==len(z['evidence'])==sum(z['rules'].values())
    assert set(z['methods'])=={'softtext','softnative','softhidden','soft12','softend'}
    assert all(v['features']==len(v['coef']) and v['grad']<1e-5 for v in z['methods'].values())
    return f

def job(op,tag=''):
    assert __debug__
    if op=='lock':
        put(E/'fit_lock.json',dict(pins=pins(),utc=now()))
        return
    assert op in ('run','check','full')
    docs=[]
    for m in K:
        out=E/'fit'/m
        if op=='run' and not (out/'seal.json').exists():
            assert tag.isalnum()
            CACHE.mkdir(parents=True,exist_ok=True)
            if I.pool.free()<3120:
                print('defer before launch',m,round(I.pool.free()),flush=True)
                return
            I.launch(out,tag,CACHE,*params(m))
        f=verify(m,op=='full');z=read(f)
        docs.append([z['evidence'],z['methods']['softtext']])
        print(m,sha(f),z['rules'],z['pairs'],z['mass'],flush=True)
    assert all(u==docs[0] for u in docs)
if __name__=='__main__':job(*sys.argv[1:])
