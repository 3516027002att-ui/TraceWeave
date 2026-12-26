"""对 Hu 等同修订稿的一个已有片段查直接引用、功能等价和区分条件。
python -B check_hu_equivalent.py manuscript.rmd
只核表达式的形式，不运行 R，不对个体数据或论文数值作推断。
"""
from itertools import permutations, product, combinations
from pathlib import Path
from sys import argv
from check_hu import checked, contrasts


def diff(a,b):
    return tuple(x-y for x,y in zip(a,b))


def main():
    src=[""]+checked(Path(argv[1]),0).read_text(encoding='utf8').splitlines()
    ops,sel=contrasts(src,1519,1530,1613)
    leaves=sorted({i for p in ops.values() for i in p if i not in ops})
    coeff={x:tuple(int(i==j) for j in range(len(leaves))) for i,x in enumerate(leaves)}
    pairs={}
    for o,(u,v) in ops.items():
        coeff[o]=diff(coeff[u],coeff[v])
        if u in ops and v in ops:
            pairs[o]=(u,v)
    base=[x for x in ops if x not in pairs]
    assert (len(leaves),len(base),len(pairs))==(6,9,3)
    alt={o:[(a,b) for a,b in permutations(base,2) if diff(coeff[a],coeff[b])==coeff[o]] for o in pairs}
    for o,p in pairs.items():
        print(o,p,alt[o])
        assert p in alt[o] and len(alt[o])==2
    a,b,c=pairs
    assert diff(coeff[a],coeff[b])==coeff[c]
    print('sexit',sel)
    assert [*pairs[a],a]==sel
    # 只在既有九项中选两项再作一次有序减法
    variants=list(product(*alt.values()))
    assert len(variants)==8
    # 读到某个中间列名的所有直接去向，几列可唯一识别每个记录？
    def fingerprint(variant,cols):
        return tuple(tuple(int(v==left)-int(v==right) for left,right in variant) for v in cols)
    for k in range(3):
        groups=[cols for cols in combinations(base,k) if len({fingerprint(v,cols) for v in variants})==len(variants)]
        print('检索列数',k,'可区分全部的组数',len(groups))
        if k<2:
            assert not groups
        else:
            assert len(groups)==9
            print('举一组',groups[0])
    # 单独读取一项没有被使用的列也能排除恰需它的路线。不可把未命中当成未使用。
    assert sorted(len({fingerprint(v,[z]) for v in variants}) for z in base)==[2]*6+[4]*3
    def reported(variant):
        return tuple(any(v in e for e in variant) for v in base)
    print('只看用没用，九项一并观察',len({reported(v) for v in variants}))
    assert len({reported(v) for v in variants})==8
    # 只保留次数时也分别检验
    from collections import Counter
    print('所用不同列数',Counter(sum(reported(v)) for v in variants))


if __name__=='__main__':
    main()
