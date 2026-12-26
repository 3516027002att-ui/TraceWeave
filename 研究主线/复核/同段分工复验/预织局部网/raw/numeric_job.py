"""Code-only specification. Numerical inputs are assembled locally and never included in the request."""
from pathlib import Path
import sys,json
B=Path(__file__).resolve().parent
from launch import check,T,K,read,write,sha
sys.path.insert(0,str(B.parent.parent))
import cue_job as j
j.SPEC,j.PLAN=B/'numeric.txt',B/'plan.md'
def inputs():
    check()
    out={}
    for i,p in enumerate(B/t/k for t in T for k in K):
        name='r%d.json'%i
        content=read(p/'output.json')
        content={n:content[n]for n in ['ids','offsets','logp']}
        content['spans']=read(p/'scores.json')['spans']
        dest=B/'numeric_data'/name
        if not dest.exists():
            assert sys.argv[1]=='ask'
            dest.parent.mkdir(exist_ok=True)
            write(dest,content)
        assert read(dest)==content
        out[name]=dest
        out['v%d.npz'%i]=p/'observations.npz'
    return out
j.inputs=inputs
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('ask','run')and sys.argv[2]in ('1','2')
    dest=B/('numeric'+sys.argv[2])
    if sys.argv[1]=='ask':
        assert len(sys.argv)==3
        if sys.argv[2]=='2':
            prev=read(B/'numeric1/run.json')
            assert not prev['outputs'] and prev['exit']
        j.ask(dest)
    else:
        assert len(sys.argv)==4
        j.run(dest,sys.argv[3])
