"""Code only. No data sent to the dsh. Three input windows chosen by public string counts."""
from pathlib import Path
import sys,json,re
S=Path(__file__).resolve().parent
sys.path.insert(0,str(S.parents[2]))
import cue_job as j
j.SPEC=S/'cross.txt';j.PLAN=S/'design.md'
def inputs():
    pat=re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
    docs=sorted((S/'text').glob('*.txt'),key=lambda p:(-len(pat.findall(p.read_bytes().decode())),p.stem))
    files={}
    for i,p in enumerate(docs[:3]):
        files[f'u{i}.txt']=p
        for h,m in enumerate(('qwen','dec','bloom','smol')):
            d=S/'runs_base'/m/p.stem
            rec=json.loads((d/'receipt.json').read_bytes())
            for key,name in [('o%d.json'%(4*i+h),'output.json'),('x%d.npz'%(4*i+h),'observations.npz')]:
                assert j.digest(d/name)==rec['files'][name]
                files[key]=d/name
    return files
j.inputs=inputs
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('ask','run') and sys.argv[2]in ('1','2')
    dst=S/('cross'+sys.argv[2])
    if sys.argv[1]=='ask':
        if sys.argv[2]=='2':assert not j.d.read(S/'cross1'/'run.json')['outputs']
        assert len(sys.argv)==3
        j.ask(dst)
    else:
        assert len(sys.argv)==4
        j.run(dst,sys.argv[3])
