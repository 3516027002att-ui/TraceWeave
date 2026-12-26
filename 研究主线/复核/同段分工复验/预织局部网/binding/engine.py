"""Use the locked CPU kernel on the visible inputs only."""
from pathlib import Path
import sys,hashlib,importlib.util,itertools
B=Path(__file__).resolve().parent
prior=B.parent/'engine.py'
assert __debug__ and hashlib.sha256(prior.read_bytes()).hexdigest()=='10c4caa72f726a30d5192e0b77741c1bc843e64207447781705d6c4b7691af21'
spec=importlib.util.spec_from_file_location('base_reader',prior)
c=importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
e=c.e
assert c.sha(B.parent/'seal.json')=='5794ff56b43433ac618b87327990a6087d1ee3b9c8bc715965d2d18fba750406'
assert c.inventory()==c.read(B.parent/'seal.json')['pins']
c.B=e.B=B
c.S=B/'seal.json'
def inventory():
    files={p.relative_to(B.parent.parent.parent).as_posix():c.sha(p)for p in [B/f for f in
        ['engine.py','guard.py','make.py','passages.json','design.md','estimate.py']]+[B.parent/'seal.json']}
    return dict(files=files,prior=c.sha(prior))
def native(k):
    rows=c.read(B/'passages.json')
    encode=e.m.tokenizer(k)
    tokens=[encode(z['text'])for z in rows]
    ids=[a.ids for a in tokens]
    tree,paths=e.trie(ids)
    o=[[[a,b]for a,b in ts.offsets]for ts in tokens]
    slots=[];groups={}
    for i,(r,path)in enumerate(zip(rows,paths,strict=True)):
        loc=[[j for j,(a,b)in enumerate(o[i]) if a<y and b>x]for x,y in r['spans']]
        assert all(len(a)==1 for a in loc[:-1])and len(loc[-1])>8
        assert all(o[i][t[0]]==s for t,s in zip(loc[:-1],r['spans'][:-1],strict=True))
        assert all(a[-1]<b[0]for a,b in zip(loc,loc[1:]))
        slots.append([[path[j]for j in l]for l in loc])
        s=list(r['text'])
        positions=[]
        for (a,b),t in zip(r['spans'][:-1],loc[:-1],strict=True):
            assert b-a==1 and s[a] in '123'
            s[a]='?'
            positions.append(t[0])
        groups.setdefault(''.join(s),[]).append((i,positions))
    assert sorted(map(len,groups.values()))==[3,3,9,9,9,9]
    diffs={1:0,2:0}
    for items in groups.values():
        for (i,t),(j,v) in itertools.combinations(items,2):
            assert v==t and o[i]==o[j]
            changed=[a for a,(x,y)in enumerate(zip(ids[i],ids[j],strict=True)) if x!=y]
            wanted=[a for a in t if rows[i]['text'][o[i][a][0]]!=rows[j]['text'][o[i][a][0]]]
            assert wanted==changed and changed and max(changed)<len(ids[i])-len(slots[i][-1])
            diffs[len(changed)]+=1
    assert diffs=={1:78,2:72}
    return tree,dict(ids=ids,paths=paths,offsets=o,slots=slots,diffs=[diffs[1],diffs[2]],nodes=len(tree.ids),unshared=sum(map(len,ids)))
c.inventory=inventory
c.native=native
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['dry']:c.preflight(False)
    elif args==['seal']:c.preflight(True)
    elif args==['check']:
        for k in c.K:c.verify(k)
    elif len(args)==2 and args[0]=='worker' and args[1]in c.K:c.work(args[1])
    else:raise ValueError(args)
