"""Independent offline enumeration check, using only text and native offsets."""
from pathlib import Path
import sys,json
S=Path(__file__).resolve().parent
sys.path.insert(0,str(S.parents[2]))
import cue_job as j
j.SPEC=S/'origin_cross.txt';j.PLAN=S/'origin_detail.md'
def inputs():
    files={}
    raw=sorted((S/'new/text').glob('*.txt'))
    assert len(raw)==158
    for i,p in enumerate(raw):
        assert j.digest(p)==p.stem
        files[f'u{i}.txt']=p
        for h,m in enumerate(('qwen','dec','bloom','smol')):
            d=S/'runs_new'/m/p.stem
            rec=json.loads((d/'receipt.json').read_bytes())
            assert j.digest(d/'output.json')==rec['files']['output.json']
            files['o%d.json'%(4*i+h)]=d/'output.json'
    return files
j.inputs=inputs
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('ask','run')and sys.argv[2]in ('1','2')
    dst=S/('origin_cross'+sys.argv[2])
    if sys.argv[1]=='ask':
        if sys.argv[2]=='2':assert not j.d.read(S/'origin_cross1'/'run.json')['outputs']
        assert len(sys.argv)==3
        j.ask(dst)
    else:
        assert len(sys.argv)==4
        j.run(dst,sys.argv[3])
