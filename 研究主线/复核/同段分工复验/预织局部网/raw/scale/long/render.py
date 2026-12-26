"""Build a source snapshot without changing the calibrated shorter worker."""
from pathlib import Path
import sys,hashlib
L=Path(__file__).resolve().parent
B=L.parent
def blob():
    assert hashlib.sha256((B/'record.py').read_bytes()).hexdigest()=='ec9a286763ab6f11e9906db8d1f40d4a0bea38e4a2e27f9c16340b4c702d7c5d'
    s=(B/'record.py').read_text(encoding='utf8')
    def rep(a,b):
        nonlocal s
        assert s.count(a)==1
        s=s.replace(a,b)
    rep('key,root=sys.argv[1:]','key,root,chunk=sys.argv[1:]\nblock_size=int(chunk)\nassert key in ("qwen","dec") and block_size in (256,384)')
    s=s[:s.index('def store(')]+(L/'blocks.py').read_text(encoding='utf8')+'\n'+s[s.index('def trace('):]
    rep('global memo,tag,level','global memo,tag,level,block_start,whole,offsets_filled\n    block_start=0;offsets_filled={}')
    rep('assert 1<n<=2048','assert 1<n<=16384\n    whole=n')
    rep("mask=torch.full((1,1,n,n),torch.finfo(torch.float32).min,device='cuda').triu(1)",'mask=None')
    rep('x=layer(x,position_embeddings=pe,attention_mask=None if linear else mask,position_ids=positions)','x=stream(layer,x,positions,pe)')
    rep('assert len(memo)==8','assert all(v==n for v in offsets_filled.values()) and len(memo)==8')
    rep('dict(size=n,sha=file.stem','dict(size=n,chunk=block_size,sha=file.stem')
    compile(s,'read.py','exec')
    return s.encode('utf8')
if __name__=='__main__':
    f=L/'reader.py';raw=blob()
    if sys.argv[1]=='write':
        with f.open('xb')as w:w.write(raw)
    assert f.read_bytes()==raw
    print(hashlib.sha256(raw).hexdigest())
