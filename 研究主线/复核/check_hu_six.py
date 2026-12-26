"""指定开发稿。只读静态表达式、版面与分词器，未执行 R、载入模型或合成数字。
python -B -X utf8 check_hu_six.py manuscript.pdf manuscript.rmd [tokenizer.json]
"""
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
import re
from sys import argv

import fitz
from tokenizers import Tokenizer
from check_hu import INLINE, checked
from check_hu_roles import read, rectangle
from check_records import TOK

ASSIGN = re.compile(r"(\w+)\s*=\s*(\w+)\s*-\s*(\w+),?")


def blocks(src, trim):
    """只抽该修订中的单行名称相减，保留不处理前后缀的失败记录。"""
    runs, row = [], []
    for n, s in enumerate(src + [""]):
        body = s.partition("#")[0].strip()
        if trim:
            body = re.sub(r"^dplyr::mutate\(\s*", "", body)
            body = re.sub(r"\)\s*%>%\s*$", "", body)
        m = ASSIGN.fullmatch(body)
        if m:
            row.append((n, *m.groups()))
        elif row:
            runs.append(row)
            row = []
    return {r[0][0]: r for r in runs}


def anonymize(row):
    """原量保留相同性，抹去名字。二次减法另存直接输入。"""
    lhs = {out:i for i,(_,out,_,_) in enumerate(row)}
    assert len(lhs) == len(row)
    ids, direct, again = {}, [], []
    for i, (_,_,a,b) in enumerate(row):
        if a in lhs or b in lhs:
            assert a in lhs and b in lhs and max(lhs[a],lhs[b]) < i
            again.append((lhs[a],lhs[b]))
        else:
            assert not again
            direct.append((ids.setdefault(a,len(ids)),ids.setdefault(b,len(ids))))
    return ids, direct, again


def anonymous_shape(edges):
    # 不输入操作数名称、标签、分组或原量顺序语义。
    verts = set().union(*map(set,edges))
    und = {frozenset(e) for e in edges}
    assert len(verts)==6 and len(und)==len(edges)==9
    tri = [set(t) for t in combinations(verts,3)
           if all(frozenset(f) in und for f in combinations(t,2))]
    assert len(tri)==2 and not tri[0]&tri[1]
    across = [e for e in und if len(e&tri[0])==1]
    assert len(across)==3 and set().union(*across)==verts
    # 固定一种匿名 6 点图，查保无向邻接的重命名。方向按其中已知的边附加。
    autos = [p for p in permutations(range(6))
             if all(frozenset((p[a],p[b])) in und for a,b in edges)]
    def compatible(known):
        return sum(all((p[edges[i][0]],p[edges[i][1]]) in edges for i in known)
                   for p in autos)
    assert len(autos)==12 and compatible(range(9))==1
    assert [compatible(ids) for ids in [(0,3),(6,7,8),(0,3,6,7,8)]]==[6,6,3]
    sizes = [sum(compatible(c)==1 for c in combinations(range(9),r)) for r in (1,2,3)]
    assert sizes==[0,0,12]
    # 重排原量编号不应影响结果。只有最后的逐列比对才涉及行内顺序。
    return tri,across,sizes


def check_blocks(src):
    raw = blocks(src,False)
    clean = blocks(src,True)
    print("只用整行正则",[(i,len(r)) for i,r in raw.items()])
    print("处理外层写法",[(i,len(r)) for i,r in clean.items()])
    assert [len(r) for r in raw.values()]==[4,4,9,7,12,12,9,9]
    assert {i:len(r) for i,r in clean.items()}=={
        344:6,556:6,810:9,981:9,1249:12,1519:12,1690:9,1830:9}
    all9 = {n:anonymize(g) for n,g in clean.items() if len(anonymize(g)[1])==9}
    assert list(all9)==[1249,1519,1690,1830]
    for n, (ids,edges,again) in all9.items():
        tri,cross,sizes = anonymous_shape(edges)
        backwards = [(5-a,5-b) for a,b in edges]
        assert anonymous_shape(backwards)[-1]==sizes
        assert again==([(0,3),(2,5),(1,4)] if n in (1249,1519) else [])
        # 解开名字核查，避免只因同形误配。
        labels = [x.split("_")[-2:] for x in ids]
        assert all(len({labels[i][0] for i in t})==1 for t in tri)
        assert all(len({labels[i][1] for i in t})==1 for t in cross)
        signed = [(labels[a],labels[b]) for a,b in edges]
        assert signed==[([i,a],[i,b]) for i in ("Self","Other")
                        for a,b in (("Good","Neutral"),("Bad","Neutral"),("Good","Bad"))]+[
                           (["Self",v],["Other",v]) for v in ("Good","Neutral","Bad")]
        # 先看在 select 中排第几列，再核实际交给 sexit 的列。
        table = src[n-6].split(" <- ")[0]
        row = [out for _,out,_,_ in clean[n]]
        if n==1690:
            assert "select(`.chain`, `.iteration`, `.draw`," in src[1701]
            assert re.findall(r"\b\w+\b"," ".join(src[1702:1705]))==row
        else:
            end = clean[n][-1][0]
            assert "select(`.chain`, `.iteration`, `.draw`," in src[end+2]
            assert row[0]+":"+row[-1] in src[end+3]
        (sel,ix), = [(j,re.search(r"\[, c\(([0-9, ]+)\)\]",s)[1])
                     for j,s in enumerate(src) if "sexit("+table+"[, c(" in s]
        chosen = tuple(map(int,ix.split(",")))
        assert sel=={1249:1373,1519:1613,1690:1772,1830:1907}[n]
        assert chosen==((4,7,13) if again else (10,11,12))
        print("行",n,"二次引用",again,"汇总行",sel,"所选列",chosen,[row[j-4] for j in chosen])
    assert src[1699].strip().startswith("#diff_diff_SO_GN")
    assert src[1705].strip().startswith("# diff_diff_SO_GN")
    print("匿名无向重命名 12，仅第一、四条方向 6，仅末三条方向 6，合读 3，九条全读 1")
    print("使方向唯一的一、二、三条边的方案数",sizes)
    return set(all9[1519][0])


def selectors(src,operands):
    assert "separate(term, c('Match', 'Identity', 'Valence'))" in src[1429]
    assert "filter(Match == 'M')" in src[1432]
    assert "names_from = c('Valence', 'Identity')" in src[1438]
    pattern = re.compile(r'(\w+) <- df_exp4a_rt1_hdi %>% dplyr::filter\(Parameter == '
                         r'"(\w+)_(\w+)"\) %>% dplyr::select\((\w+)\) %>%')
    params, names = {}, {}
    for n,s in enumerate(src):
        m = pattern.fullmatch(s.strip())
        if m:
            name,v,i,stat = m.groups()
            assert 1448<=n<=1509 and name not in names
            key = i.lower(),v.lower()
            assert "M_"+i+"_"+v in operands
            names[name] = key,stat
            assert stat not in params.setdefault(key,{})
            params[key][stat] = n
    assert len(params)==6 and len(names)==18
    assert all(set(t)=={"Median","CI_low","CI_high"} for t in params.values())
    in_body = [names[name] for name in INLINE.findall(src[1628])]
    printed = list(product(("self","other"),("good","neutral")))
    assert in_body==[(key,t) for key in printed for t in ("Median","CI_low","CI_high")]
    assert set(params)-set(printed)=={("self","bad"),("other","bad")}
    print("静态选择",params,"第 1628 行内嵌",printed)
    return params


def prefix(pages,terms,params,tok):
    # 这里只用第 8 页列出的 3a 词汇提议。另核 4a 本次设计、两项 4a 比较和源码。
    (page,_,cells), = rectangle(pages)
    assert page==8 and "in Experiment 3a, there were six conditions" in pages[page]
    assert set(params)=={(i,v) for v,i in cells}
    assert "In Experiment 4a" in pages[9] and "two labels (self vs. other)" in pages[9]
    assert "the labels of different moral characters in the shapes" in pages[9]
    assert terms==[(n,i,"good","neutral") for n in (15,16) for i in ("self","other")]+[
        (16,v,"self","other") for v in ("good","neutral","bad")]
    assert "as well as the difference between them" in pages[16]
    assert "In experiment 4a" in pages[21] and "moral character 412 were task-irrelevant" in pages[21]
    p = pages[22]
    first = p.index("RTs in matched trials.")
    stop = p.index("median =",first)+len("median =")
    i0,v0 = p.index("self",first),p.index("good",first)
    assert (i0,v0,stop)==(1173,1201,1266) and p[stop:].startswith(" 633,")
    t = Tokenizer.from_file(str(checked(tok,2)))
    e = t.encode(p,add_special_tokens=False)
    for a,b,s in ((458,460,"matched trials"),(464,465,"self"),(474,475,"good"),
                  (479,480,"the"),(482,483,"the"),(489,492,"633"),
                  (517,518,"neutral"),(523,526,"647")):
        assert p[e.offsets[a][0]:e.offsets[b-1][1]].strip()==s
    assert e.offsets[487][1]==stop and e.offsets[488]==(1266,1267)
    seq = {}
    for i,v in sorted(params):
        x = p[:i0]+i+p[i0+4:v0]+v+p[v0+4:stop]
        enc = t.encode(x,add_special_tokens=False)
        z = seq[i,v] = enc.ids
        assert len(z)==488
        assert (z[464],z[474])==({"self":701,"other":1520}[i],
                                 {"good":1603,"neutral":20002,"bad":3743}[v])
    assert seq["self","good"]==e.ids[:488]
    pairs = Counter()
    for a,b in combinations(seq,2):
        diff = tuple(j for j,(u,v) in enumerate(zip(seq[a],seq[b],strict=True)) if u!=v)
        assert diff==tuple(j for j,x,y in zip((464,474),a,b) if x!=y)
        pairs[diff]+=1
    assert pairs==Counter({(464,):3,(474,):6,(464,474):6})
    print("六份 488 项前缀，15 对正好改变",pairs)
    print("两处冠词在所有版本均为",seq["self","good"][479],seq["self","good"][482])


def main():
    src = [""]+checked(Path(argv[2]),0).read_text(encoding="utf8").splitlines()
    with fitz.open(checked(Path(argv[1]),1)) as doc:
        pages,terms,_=read(doc)
    params = selectors(src,check_blocks(src))
    prefix(pages,terms,params,Path(argv[3]) if len(argv)==4 else TOK)
    print("OK")


if __name__=="__main__":
    if not __debug__ or len(argv) not in (3,4):
        raise SystemExit(__doc__)
    main()
