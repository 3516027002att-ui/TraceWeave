from pathlib import Path
import json,sys
G=Path(__file__).resolve().parent
sys.path.insert(0,str(G.parents[3]))
import cue_job as j
j.SPEC=G/'audit.txt';j.PLAN=G/'audit.md'
def items():
    for kind in ['dev','test']:
        a=G.parent/'long'/kind
        assert j.digest(a/'private.json')==j.d.read(a/'input.json')['graph']
        for k,v in j.d.read(a/'private.json').items():
            f=G.parents[4]/v['path'];assert j.digest(f)==v['source']
            yield kind,k,f
def inputs():
    x={f'u{i}.xml':f for i,(_,_,f)in enumerate(items())}
    assert len(x)==788
    return x
j.inputs=inputs
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('ask','run')and sys.argv[2]in ('1','2')
    dst=G/('audit'+sys.argv[2])
    if sys.argv[1]=='ask':
        if sys.argv[2]=='2':assert not j.d.read(G/'audit1'/'run.json')['outputs']
        assert len(sys.argv)==3
        j.ask(dst)
    else:
        assert len(sys.argv)==4
        j.run(dst,sys.argv[3])
