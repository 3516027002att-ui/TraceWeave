"""Single-thread offline execution. Reuse limits without reusing old receipt paths."""
from pathlib import Path
import sys,hashlib,importlib.util
assert __debug__ and len(sys.argv)==1
B=Path(__file__).resolve().parent
path=B.parent/'指代四模型/guard.py'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='6866cfeed78f079c125a178dfbe43fddb41ecfaa20e103ddf063f155c0d017c7'
spec=importlib.util.spec_from_file_location("bounded_guard",path)
g=importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
g.B=B
if __name__=='__main__':
    for k in ('qwen','dec','bloom','smol'):g.main(k)
