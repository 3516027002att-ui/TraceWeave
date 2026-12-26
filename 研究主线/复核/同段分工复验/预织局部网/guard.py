"""Bounded CPU-only inference. One attempt per model."""
import sys,importlib.util,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent
p=B.parent/'指代四模型/guard.py'
assert __debug__ and sys.argv[1:]==[]
assert hashlib.sha256(p.read_bytes()).hexdigest()=='6866cfeed78f079c125a178dfbe43fddb41ecfaa20e103ddf063f155c0d017c7'
spec=importlib.util.spec_from_file_location('guard12',p)
g=importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
g.B=B
if __name__=='__main__':
    for k in ('qwen','dec','bloom','smol'):g.main(k)
