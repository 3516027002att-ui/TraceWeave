"""Exact address costs and within-layout witnesses. Uses only already sealed versions and tokenizer files."""
from pathlib import Path
from functools import cache
from itertools import combinations
from collections import defaultdict,Counter
import json,hashlib
import dual_verify as d
D=Path(__file__).resolve().parent
def audit():
    raw=(D/'移动副词重算结果.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='6e735e4c0712d9ca24b558fa7e9afa8b226d4d4d17363b49e8f90eb7cba625e0'
    shift=json.loads(raw)['results']
    base=d.variants()[1][:4]
    moved=[s.replace('there is a uni-directional','there is also a uni-directional').replace('is also confirmed.','is confirmed.')for s in base]
    assert len(set(base+moved))==8
    for k,path in d.db.inputs().items():
        if k=='pack.json':continue
        model=k[:-5]
        ref=shift[model]
        t=d.Tokenizer.from_file(str(path))
        t.no_truncation()
        t.no_padding()
        rows=[t.encode(v,add_special_tokens=False).ids for v in base+moved]
        assert all(Counter(r)==Counter(rows[0])for r in rows)
        K=tuple(range(8))
        cols=[i for i,v in enumerate(zip(*rows,strict=True)) if len(set(v))>1]
        # Projections onto the two layouts, unconditional and conditional.
        def split(st,j):
            parts=defaultdict(list)
            for u in st:parts[rows[u][j]].append(u)
            return [tuple(L)for L in parts.values()]
        layout=[i for i in cols if all(len(split(st,i))==1 for st in (K[:4],K[4:]))]
        def safe(st,S,x=None):
            return all(any(rows[a][i]!=rows[b][i]for i in S)for a,b in combinations(st,2)
                       if (b-a)%2 and (x is None or x in (a,b)))
        def minimal(st,x=None):return {frozenset(a) for a in d.powers([rows[i]for i in st],[i%2 for i in st],st.index(x)if x is not None else None)}
        # Enumerate both conditional domains independently of the original 8-way conflict computation.
        unshifted=minimal(K[:4])
        assert {frozenset(j+1 for j in s)for s in unshifted}==minimal(K[4:])
        by_case=[]
        for u,sets in enumerate(ref['shift']['local']):
            st=K[:4]if u<4 else K[4:]
            local=minimal(st,u)
            if u>=4:
                assert {frozenset(j+1 for j in s)for s in minimal(K[:4],u-4)}==local
            both={frozenset(a)for a in sets}
            survivor=both&local
            # Every nonconstant target has nonempty evidence. No helper survives as role just by locating layout.
            pure=0
            for S in both:
                assert safe(K,S,u) and all(not safe(K,S-{j},u)for j in S)
                keep={j for j in S if not safe(st,S-{j},u)}
                assert keep==set.intersection(*(set(x)for x in local if x<=S))
                assert (keep==S)==(S in survivor) and not keep.intersection(layout)
                pure+=bool(set(layout)&S)
            by_case.append((len(both),len(survivor),pure))
        marker=ref['marker']
        assert [t.decode([x[marker]])for x in rows]==ref['text'][:8]
        assert rows[0][marker]==rows[5][marker]
        assert len(layout)==(23 if model=='smol' else 22)
        assert by_case[0]==(len(layout)+8,3,len(layout))
        assert sorted(sorted(s)for s in minimal(K[:4],0) if len(s)==1)==[[marker]]
        assert [s for s in ref['shift']['local'][0]if marker not in s]==[[marker-3,marker-2],[marker-3,marker-1],[marker-3,marker+1]]
        assert all(len(s)==3 for s in ref['shift']['common'])and len(ref['shift']['common'])==7
        assert not any(safe(K,f)for f in combinations(cols,2))
        # Optimize worst-case and total path lengths separately. Uniform weighting only for illustration.
        @cache
        def queries(st):
            if len({i%2 for i in st})==1:return 0,0,(),()
            q={}
            for j in cols:
                parts=split(st,j)
                if len(parts)==1:continue
                sub=[queries(g)for g in parts]
                q[j]=(1+max(x[0]for x in sub),len(st)+sum(x[1]for x in sub))
            w=min(x[0]for x in q.values())
            a=min(x[1]for x in q.values())
            return w,a,tuple(j for j,v in q.items()if v[0]==w),tuple(j for j,v in q.items()if v[1]==a)
        worst,total,iw,ia=queries(K)
        assert (worst,total,ia)==(2,14,(marker-1,marker+1))
        # A concrete adaptive two-probe rule, no free layout oracle.
        cost=0
        for group in split(K,marker-1):
            word=t.decode([rows[group[0]][marker-1]]).strip()
            addr={'distribution':marker-3,'from':None,'to':None,'income':marker-2,'globalization':marker-2}[word]
            cost+=len(group)*(1+(addr is not None))
            if addr is None:assert len(group)==1
            else:assert safe(group,[addr])
        assert cost==total
        print(model,'layout-only',layout,'(sets,also-minimal-in-layout,with-layout-only)',by_case,
              'worst/total',worst,total,'first',iw,ia)
        del t
if __name__=='__main__':
    assert __debug__
    audit()
