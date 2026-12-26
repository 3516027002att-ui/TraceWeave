"""Keep only the already-verified cosine arrays, without computing new similarities."""
from pathlib import Path
import numpy as np,json
def main():
    docs=json.loads(Path('局部.json').read_bytes())
    out=Path('余弦原值.npz')
    with np.load('词句向量/result.npz',allow_pickle=False) as z:
        assert set(z.files)=={k+s for k in docs for s in ('_p','_f','_cos','_parts')}
        original={k+'_cos':z[k+'_cos'] for k in docs}
    if not out.exists():
        with out.open('xb') as f:np.savez(f,**original)
    with np.load(out,allow_pickle=False) as z:
        assert list(original)==z.files
        for k,m in original.items():
            assert m.dtype==z[k].dtype and m.shape==z[k].shape and m.tobytes()==z[k].tobytes()
    print(len(original))
if __name__=='__main__':main()
