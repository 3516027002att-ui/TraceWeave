"""Apply the locked forward operator to a single true chronological paragraph stream."""
import sys,importlib.util,hashlib
from pathlib import Path
assert __debug__
B=Path(__file__).resolve().parent
prior=B.parent/'engine.py'
spec=importlib.util.spec_from_file_location('probe',prior)
c=importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
e=c.e
assert c.sha(B.parent/'seal.json')=='5794ff56b43433ac618b87327990a6087d1ee3b9c8bc715965d2d18fba750406'
assert c.inventory()==c.read(B.parent/'seal.json')['pins']
c.B=e.B=B
c.S=B/'seal.json'
def inventory():
    files={p.relative_to(B.parent.parent.parent).as_posix():c.sha(p) for p in [B/name for name in
        ['engine.py','guard.py','stream.json','build.py','design.md','propose.py']]}
    files[(B.parent/'seal.json').relative_to(B.parent.parent.parent).as_posix()]=c.sha(B.parent/'seal.json')
    return dict(files=files,prior=c.sha(prior))
def native(k):
    data=c.read(B/'stream.json')
    enc=e.m.tokenizer(k)(data['text'])
    ids=enc.ids
    tree,paths=e.trie([ids])
    offsets=[list(a)for a in enc.offsets]
    spans=[[j for j,(i,h)in enumerate(offsets) if i<end and h>start] for start,end in data['spans']]
    shared=sorted({i for a,b in zip(spans,spans[1:]) for i in set(a)&set(b)})
    assert shared==([570,578,835,843] if k=='bloom' else [])
    assert all(data['text'][slice(*offsets[j])]=='. (' for j in shared)
    spans=[[i for i in span if i not in shared]for span in spans]
    assert all(spans) and all(a[-1]<b[0]for a,b in zip(spans,spans[1:]))
    assert paths==[list(range(len(ids)))]
    return tree,dict(ids=[ids],paths=paths,offsets=[offsets],slots=[spans],shared=shared,nodes=len(ids),unshared=len(ids))
c.inventory=inventory
c.native=native
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['dry']:c.preflight(False)
    elif args==['seal']:c.preflight(True)
    elif args==['check']:
        for k in c.K:c.verify(k)
    elif len(args)==2 and args[0]=='worker'and args[1]in c.K:c.work(args[1])
    else:raise ValueError(args)
