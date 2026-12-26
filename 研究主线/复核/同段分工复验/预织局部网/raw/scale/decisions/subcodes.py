"""Replay the returned implementation offline, altering only the match start, never the original receipt."""
from table_compare import *
import tempfile,subprocess,time,shutil,hashlib
def run(write):
    src=G/'audit1'/'cue.py'
    assert j.digest(src)=='4cc7c904a7f1d704ce2232f2fb4c93e206e2b10f3ac1a4d5dfdaf928f07f6425'
    s=src.read_text(encoding='utf8')
    a,b='SUB_RE.match(text, match.end())','SUB_RE.match(text[match.end():])'
    assert s.count(a)==1
    fixed=s.replace(a,b)
    info=G/'table_compare.json'
    with tempfile.TemporaryDirectory(prefix='opinion_sub_')as wd:
        t=Path(wd)
        for name,f in inputs().items():shutil.copyfile(f,t/name)
        (t/'cue.py').write_text(fixed,encoding='utf8')
        subprocess.run([sys.executable,'-B','-I','-X','utf8','cue.py'],cwd=wd,capture_output=True,check=True,timeout=90,creationflags=subprocess.CREATE_NO_WINDOW)
        results=json.loads((t/'cues.json').read_bytes())
        assert results==[own(f)for _,_,f in items()]
        result=dict(original=j.digest(src),before=j.digest(info),replace=[a,b],source=j.digest(Path(__file__)),fixed=j.digest(t/'cue.py'),output=j.digest(t/'cues.json'),docs=len(results),subflags=sum(u[-1]for f in results for r in f for u in r[2]))
    f=G/'subcodes.json'
    if write:j.d.write(f,result)
    assert j.d.read(f)==result
    print(j.digest(f),result['docs'],result['subflags'])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
