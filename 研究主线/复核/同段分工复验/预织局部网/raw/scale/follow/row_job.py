from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[3]))
import cue_job as j
j.PLAN=X/'row_audit.md';j.SPEC=X/'row_audit.txt'
def inputs():
    files={}
    for k in ('dev','test'):
        folder=X.parent/'decisions'/k
        p=folder/'private.json'
        assert j.digest(p)==j.d.read(folder/'plan.json')['graph']
        for doc in j.d.read(p).values():
            f=X.parents[4]/doc['path'];assert j.digest(f)==doc['source']
            files[f'u{len(files)}.xml']=f
    assert len(files)==1042
    return files
j.inputs=inputs
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ['ask','run']and sys.argv[2]in ['1','2']
    out=X/('rows'+sys.argv[2])
    if sys.argv[1]=='ask':
        assert len(sys.argv)==3
        if sys.argv[2]=='2':assert not j.d.read(X/'rows1'/'run.json')['outputs']
        j.ask(out)
    else:
        assert len(sys.argv)==4
        j.run(out,sys.argv[3])
