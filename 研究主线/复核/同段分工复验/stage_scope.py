"""Keep scoring separate from post-hoc interpretation. No labels in staging."""
from stage_old import H, O, KEYS, FIELDS, NAME, read, sys, Path, digest, np, copy, exclusive, json, lock, sealed, validate_provider
TASK='改排名范围'
META=[H/(TASK+f)for f in ('前.md','.txt')]+[H/'再列一段交回.json',H/(NAME+'交回.json'),H/'核验前总封存.json',
    H/'原位分数封存.json',O/'提议齐备.json',O/'相同输入封存.json',H/'两批逐项影响.json',H/'stage_scope.py',H/'stage_old.py']
NEW=read(H/'盲读位置.json')
OLD=read(O/'answers.json')
def material(work,stage):
    if stage:work.mkdir()
    if stage:copy(H/'再列一段/duplicate.py',work/'duplicate.py')
    assert digest(work/'duplicate.py')==digest(H/'再列一段/duplicate.py')
    names=['duplicate.py']
    for tag,docs,src in [('old',KEYS,O/'相同输入/fixed.npz'),('new',list(NEW),H/'原位分数/scores.npz')]:
        values={k:dict(slots=[dict(p=row['p'])for row in (NEW[k] if tag=='new' else OLD[k]['slots'])])for k in docs}
        f=work/(tag+'.json')
        if stage:exclusive(f,json.dumps(values).encode())
        assert values==read(f)
        tables=[k+'_b_'+m for k in docs for m in FIELDS]
        t=work/(tag+'.npz')
        with np.load(src)as z:
            if stage:np.savez(t,**{s:z[s]for s in tables})
            with np.load(t)as q:
                assert set(q.files)==set(tables)
                for s in tables:assert np.array_equal(z[s],q[s])
        names+=[f.name,t.name]
    return {s:digest(work/s)for s in names}

if __name__=='__main__':
    assert __debug__
    cmd,work=sys.argv[1],Path(sys.argv[2])
    for p in META[2:8]:sealed(p)
    pre=H/(TASK+'前.json')
    reg=H/(TASK+'输入.json')
    if cmd=='prepare':
        exclusive(reg,json.dumps(material(work,True),indent=1).encode())
        lock(pre,META+[reg])
        print('41 articles')
    else:
        assert cmd=='collect'
        sealed(pre)
        assert material(work,False)==read(reg)
        out=H/TASK
        run=read(out/'run.json')
        validate_provider(run)
        assert run['exit']==0 and run['spec_sha256']==digest(H/(TASK+'.txt'))
        for name in ('scope.py','scope.npz','stats.json'):copy(work/name,out/name)
        for f in work.iterdir():
            if f.is_file()and f.name not in read(reg):copy(f,out/f.name)
        lock(H/(TASK+'交回.json'),[pre,*out.iterdir()])
        print(read(out/'stats.json'))
