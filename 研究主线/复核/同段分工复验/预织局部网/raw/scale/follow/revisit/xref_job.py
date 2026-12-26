from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent
X=R.parent
sys.path.insert(0,str(X.parents[3]))
import cue_job as j
j.PLAN=R/'xref.md';j.SPEC=R/'xref.txt'
def docs():
    for wave,path in zip(('long','hold','main','extra'),(X.parent/'decisions/dev',X.parent/'decisions/test',X/'joint',X/'extra/joint')):
        f=path/'private.json'
        assert j.digest(f)==json.loads((path/'plan.json').read_bytes())['graph']
        for k,x in sorted(json.loads(f.read_bytes()).items()):
            p=X.parents[4]/x['path']
            assert j.digest(p)==x['source']
            yield wave,k,x,p
def inputs():
    out={f'u{i}.xml':p for i,(_,_,_,p)in enumerate(docs())}
    assert len(out)==1566
    return out
j.inputs=inputs
if __name__=='__main__':
    dest=R/'xref1'
    assert __debug__
    if sys.argv[1:]==['ask']:j.ask(dest)
    elif sys.argv[1]=='run'and len(sys.argv)==3:j.run(dest,sys.argv[2])
    else:raise ValueError()
