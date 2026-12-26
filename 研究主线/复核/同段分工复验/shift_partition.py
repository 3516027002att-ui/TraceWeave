"""Exact column partition compression. Keeps shift.py and its initial failure intact."""
import sys,itertools,inspect
from collections import defaultdict
import shift as old
from shift import D,j
Q=D/'移动副词重算封存.json'
R=D/'移动副词重算结果.json'
def pins():
    assert j.d.read(old.S)['hash']==old.pins()
    return {p.name:j.digest(p)for p in [old.S,D/'移动副词初检失败.md',D/'shift_partition.py']}
def solve(rows,labs,i):
    group=defaultdict(list)
    for k,col in enumerate(zip(*rows,strict=True)):
        label=[col.index(x) for x in col]
        if max(label):group[tuple(label)].append(k)
    cols=list(group)
    reduced=list(zip(*cols,strict=True))
    assert 0<len(cols)<17
    family=old_powers(reduced,labs,i)
    ans={frozenset(row) for f in family for row in itertools.product(*(group[cols[k]] for k in f))}
    pairs=[(u,v)for u,v in itertools.combinations(range(len(labs)),2) if labs[u]!=labs[v] and (i is None or i in (u,v))]
    def safe(S):return all(any(rows[u][k]!=rows[v][k]for k in S) for u,v in pairs)
    # Separate proof of completeness on the original column indices, no use of compressed partitions.
    exact={frozenset()}
    for u,v in pairs:
        diff={k for k,(a,b)in enumerate(zip(rows[u],rows[v],strict=True))if a!=b}
        new={t for s in exact for t in ([s] if s&diff else [s|{k}for k in diff])}
        exact={s for s in new if not any(t<s for t in new)}
    assert exact==ans and all(safe(s) and not any(safe(s-{k})for k in s)for s in ans)
    return ans
old_powers=old.powers
def compute():
    old.powers=solve
    out=old.compute()
    slots,src=old.variants()
    src=src[:4]
    edits=[s.replace('running '+' '.join(slots[i][4:]),'running '+' '.join(slots[i][4:]).replace('income distribution','IE').replace('globalization','Glob')) for i,s in enumerate(src)]
    for k,p in old.db.inputs().items():
        if k=='pack.json':continue
        key=k[:-5]
        tk=old.Tokenizer.from_file(str(p))
        tk.no_truncation()
        tk.no_padding()
        rows=[tk.encode(s,add_special_tokens=False).ids for s in src+edits]
        n=max(map(len,rows))
        rows=[row+[-1]*(n-len(row)) for row in rows]
        def ans(i):return sorted([sorted(s)for s in solve(rows,[0,1,0,1]*2,i)],key=lambda x:(len(x),x))
        out[key]['mixed']={'common':ans(None),'local':[ans(i)for i in range(8)]}
        assert [s[0]for s in out[key]['mixed']['local'][0] if len(s)==1]==out[key]['mixedOriginalSingles']
        del tk
    return out
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and not old.O.exists()
    if sys.argv[1]=='seal':j.d.write(Q,dict(when=j.d.utc(),hash=pins()))
    else:
        assert j.d.read(Q)['hash']==pins()
        if sys.argv[1]=='run':
            assert not R.exists()
            result=compute()
            j.d.write(R,dict(when=j.d.utc(),seal=j.digest(Q),results=result))
        elif sys.argv[1]=='check':
            result=compute()
            assert j.d.read(R)['seal']==j.digest(Q)and j.d.read(R)['results']==result
        else:raise ValueError('seal | run | check')
        from collections import Counter
        for k,rows in result.items():
            print(k,rows['marker'],rows['text'],rows['lengths'][0::4])
            for group in ('source','plusOne','shift','abbrev','mixed'):
                v=rows[group]
                print(group,'local', [min(map(len,t))for t in v['local']], 'orig sizes',dict(Counter(map(len,v['local'][0]))),'common',dict(Counter(map(len,v['common']))))
                if k=='qwen':print('eg',v['local'][0][:5],v['common'][:4])
