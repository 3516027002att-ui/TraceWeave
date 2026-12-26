"""Idempotent guard, single CPU thread, same caps as the first run."""
import sys,hashlib,importlib.util
from pathlib import Path
assert __debug__ and sys.argv[1:]==[]
B=Path(__file__).resolve().parent
p=B.parent.parent/'指代四模型/guard.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='6866cfeed78f079c125a178dfbe43fddb41ecfaa20e103ddf063f155c0d017c7'
spec=importlib.util.spec_from_file_location('guard12',p)
g=importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
g.B=B
if __name__=='__main__':
    for k in ('qwen','dec','bloom','smol'):g.main(k)
