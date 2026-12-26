"""Use the existing route-checked code-only runner. No inference or substitution."""
from pathlib import Path
import sys
B=Path(__file__).resolve().parent
D=B.parent
sys.path.insert(0,str(D))
import cue_job as j
d=j.d
j.SPEC=B/'batch.txt'
j.PLAN=B/'design.md'
S=B/'batch.lock.json'
dest=D/'指代配对程序1'
def files():
    paths={'cases.json':B/'cases.json'}
    for k in ('qwen','dec','bloom','smol'):
        g=d.read(B/(k+'.guard.json'))
        assert g['status']=='ok' and g['seal']==j.digest(B/'seal.json')
        name=k+'.json'
        assert j.digest(B/name)==g['files'][name]
        paths[name]=B/name
    return paths
j.inputs=files
def pins():
    src=[Path(__file__),j.PLAN,j.SPEC,B/'seal.json',B/'literal.py',Path(j.__file__),D/'return_code.py',D/'dispatch_fifty.py',j.B/'dispatch.py']
    return {f.relative_to(D.parent).as_posix():j.digest(f) for f in [*src,*files().values()]}
def main():
    assert __debug__
    if sys.argv[1:]==['seal']:
        d.write(S,dict(time=d.utc(),files=pins(),tries=1))
        return
    assert d.read(S)['files']==pins()
    if sys.argv[1:]==['ask']:j.ask(dest)
    elif len(sys.argv)==3 and sys.argv[1]=='run':j.run(dest,sys.argv[2])
    else:raise SystemExit('seal | ask | run DIGEST')
if __name__=='__main__':main()
