from run import *
import numpy as np
def compare(kind,write):
    short=kind=='short'
    texts,seal=registry(kind)
    keys=sorted(texts)if short else [read(L/kind/'input.json')['longest']]
    result={}
    for m in ('qwen','dec'):
        for h in keys:
            x=(B/'runs_pilot'/m if short else loc(kind,'other',m))/h
            y=loc(kind,'trial'if short else 'main',m)/h
            if short:check_receipt(x,m,h)
            else:verifyone(x,m,h,256)
            verifyone(y,m,h,384)
            a,b=read(x/'output.json'),read(y/'output.json')
            assert a['ids']==b['ids'] and a['offsets']==b['offsets']
            n=len(a['ids']);err={}
            with np.load(x/'observations.npz',allow_pickle=False)as f,np.load(y/'observations.npz',allow_pickle=False)as g:
                assert set(f.files)==set(g.files)=={'h0','q12','k12','h12','qend','kend','hend','norm'}
                for key in f.files:
                    p=f[key];q=g[key];assert p.shape==q.shape and len(q)==n
                    dd=xx=0.
                    for i in range(0,n,256):
                        u=p[i:i+256].astype('f8');v=u-q[i:i+256]
                        xx+=float((u*u).sum());dd+=float((v*v).sum())
                    err[key]=(dd/xx)**.5
                    del p,q
            best=sum(z==t for z,t in zip(a['best'],b['best'],strict=True));ranks=sum(z==t for z,t in zip(a['rank'],b['rank'],strict=True))
            maxlp=max(abs(z-t)for z,t in zip(a['logp'],b['logp'],strict=True))
            passed=max(err.values())<.001 and best/n>=.99 and maxlp<.02
            result[m+'/'+h]=dict(files=[sha(x/'receipt.json'),sha(y/'receipt.json')],size=n,errors=err,best=best,ranks=ranks,logp=maxlp,passed=passed)
            print(kind,m,h[:8],n,best,ranks,maxlp,max(err.values()),passed,flush=True)
    pin=dict(source=sha(Path(__file__)),manifest=seal,worker=sha(L/'reader.py'),ops=sha(L/'forward.md'),rows=result)
    ok=all(u['passed']for u in result.values())
    out=L/'short_ok.json'if short else L/kind/'long_ok.json'
    if not ok:out=out.with_name(out.name.replace('_ok','_failed'))
    if write:put(out,pin)
    assert read(out)==pin and ok
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check') and sys.argv[2] in ('short','dev')
    compare(sys.argv[2],sys.argv[1]=='write')
