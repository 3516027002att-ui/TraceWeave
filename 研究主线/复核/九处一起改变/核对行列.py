"""Verify a single correction with a 9-cycle before seeing any mixed-variant scores."""
from pathlib import Path
import importlib.util
import numpy as np
import argparse
P=Path(__file__).resolve().parent
source=(P/'计分实现/grid.py').read_bytes()
needle=b'vals = B[:, q]'
assert source.count(needle)==1
new=source.replace(needle,b'vals = B[q, :]')
path=P/'grid.py'
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--write',action='store_true')
    args=a.parse_args()
    if args.write:
        with path.open('xb') as h:h.write(new)
    assert path.read_bytes()==new
    for f,offset in [(P/'计分实现/grid.py',-1),(path,1)]:
        spec=importlib.util.spec_from_file_location('check_columns',f)
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        shifted=np.roll(np.eye(9),1,axis=1)
        w=mod.compute_full(shifted)
        assert w==[(q+offset)%9 for q in range(9)]
        assert mod.compute_full(np.ones_like(shifted))==[-1]*9
        print(f.relative_to(P),w)
