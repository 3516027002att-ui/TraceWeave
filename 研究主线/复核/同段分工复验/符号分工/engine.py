"""Reuse the 12-block reader without changing its original files or old data."""
from pathlib import Path
import importlib.util,sys,hashlib
assert __debug__
B=Path(__file__).resolve().parent
prior=B.parent/'指代四模型'/'engine.py'
assert hashlib.sha256(prior.read_bytes()).hexdigest()=='7962095b325934cc3d51dea739a9e21b03ff310d6aa54962d7cd28ac0eaf0f30'
spec=importlib.util.spec_from_file_location("old_reader",prior)
e=importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
e.B,e.C,e.S=B,B/'cases.json',B/'seal.json'
old_inv=e.inventory
def pins():
    rec=old_inv()
    del rec['files'][(B.parent/'后三类补取/w19.xml').relative_to(B.parent.parent).as_posix()]
    for p in (B.parent/'后三类补取/w01.xml',B/'score.py'):
        rec['files'][p.relative_to(B.parent.parent).as_posix()]=e.sha(p)
    rec['implementation']=e.sha(prior)
    return rec
e.inventory=pins
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['dry']:e.selftest();e.preflight()
    elif args==['seal']:e.preflight(True)
    elif args==['check']:
        for k in e.KEYS:e.verify(k)
    elif len(args)==2 and args[0]=='worker' and args[1]in e.KEYS:e.work(args[1])
    else:raise SystemExit('dry | seal | check | worker k')
