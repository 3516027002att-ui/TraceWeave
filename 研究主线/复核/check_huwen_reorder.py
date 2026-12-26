"""只核已读合编本的字符串、原生分词与诊断改写。没有模型推理或自动语义金标。
python -B -X utf8 check_huwen_reorder.py [local.html] [tokenizer.json]
"""
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path
import re
from sys import argv
from tempfile import gettempdir

from tokenizers import Tokenizer
from check_hu import checked
from check_huwen_gaps import anthology
from check_huwen_roles import chunks
from check_records import TOK


def quotes(p):
    return [(m.start(1),m[1]) for m in re.finditer("「([^「」]+)」",p)]


def sets_of_three(ps,sect):
    for n,p in enumerate(ps[:-1]):
        if sect[n]!=sect[n+1]:
            continue
        by = defaultdict(list)
        for i,t in quotes(p):
            if len(t)>1:
                by[t[:2]].append((i,t))
        for family in by.values():
            for q in combinations(family,3):
                if len(set(v for _,v in q))==3:
                    yield n,q


def keys(t,k):
    return {t[i:i+k] for i in range(len(t)-k+1)
            if re.fullmatch("[\u4e00-\u9fff]+",t[i:i+k])}


def align(q,s,k=2,r=3):
    sets = [keys(v,k) for _,v in q]
    own = [a - set().union(*(v for j,v in enumerate(sets) if j!=i)) for i,a in enumerate(sets)]
    matrix = [[keys(t,k)&u for u in own] for _,t in chunks(s)]
    opts = []
    for i in range(len(matrix)):
        for j,h in combinations(range(i+1,min(len(matrix),i+r+1)),2):
            for z in permutations(range(3)):
                value = tuple(len(matrix[a][b]) for a,b in zip((i,j,h),z))
                if min(value):
                    opts.append((sum(value),(i,j,h),z,value))
    return sorted(opts,reverse=True),matrix


def candidates(ps,sect,tk):
    """不输入段号、专名、连接词或题目。未命中的整段留空。"""
    seen = Counter()
    edges = []
    for p in ps:
        tok = tk.encode(p,add_special_tokens=False)
        first = {i:p[i:j] for i,j in tok.offsets if j-i>=2}
        starts = {i:first[i] for i,_ in chunks(p) if i in first}
        seen.update(starts.values())
        edges.append(starts)
    for n,q in sets_of_three(ps,sect):
        s = ps[n+1]
        opts,mat = align(q,s)
        print("三处不同引文",n,[j for j,_ in q],"下一段接法",len(opts))
        if not opts:
            continue
        parts = chunks(s)
        elsewhere = seen-Counter(edges[n+1].values())
        for score,loc,route,sub in opts:
            extra = []
            for block in range(loc[0],loc[-1]+1):
                j,t = parts[block]
                v = edges[n+1].get(j)
                if v and elsewhere[v] and not any(v in a for _,a in q):
                    extra.append((j,v,elsewhere[v]))
            yield n,q,score,loc,route,sub,extra


def unquoted(ps,sect,k=4):
    """删去所有直角引号，重新定位重复三次、前一字有异的同长汉字串。"""
    bare=[p.replace("「","").replace("」","") for p in ps]
    assert not list(sets_of_three(bare,sect))
    for n,p in enumerate(bare[:-1]):
        if sect[n]!=sect[n+1]:
            continue
        by=defaultdict(list)
        for i in range(len(p)-k+1):
            t=p[i:i+k]
            if re.fullmatch("[\u4e00-\u9fff]+",t):
                by[t].append(i)
        for z,at in by.items():
            if len(at)!=3 or len({p[i-1] if i else None for i in at})<2:
                continue
            if min(y-x for x,y in zip(at,at[1:]))<k:
                continue
            q = [(i,re.split("[。！？；]",p[i:j])[0]) for i,j in zip(at,at[1:]+[len(p)])]
            opts,mat=align(q,bare[n+1])
            yield n,z,q,opts,mat,bare[n+1]


def check(ps,sect,tk):
    assert sum(len(quotes(p)) for p in ps)==126
    found = list(candidates(ps,sect,tk))
    bare = list(unquoted(ps,sect))
    print("去引号重找",len(bare),[(i,z,len(o)) for i,z,_,o,_,_ in bare if o])
    assert len(bare)==28 and [(i,len(o)) for i,z,t,o,a,v in bare if o]==[(68,2),(69,3),(90,1)]
    for i,z,t,o,m,v in bare:
        if not o:
            continue
        print("另找的片段",i,[s[:24] for _,s in t])
        _,picked,order,counts=o[0]
        print("所接",[(chunks(v)[j][1],sorted(m[j][a])) for j,a in zip(picked,order)])
        if i==69:
            assert (picked,order,counts)==((23,24,26),(0,2,1),(3,3,7))
    assert [n for n,_ in sets_of_three(ps,sect)]==[54,69]
    assert len(found)==3 and {f[0] for f in found}=={69}
    n,q,score,loc,route,sub,extra = found[0]
    s = ps[n+1]
    print("第一项",score,loc,route,sub,extra)
    assert (score,loc,route,sub)==(13,(23,24,26),(0,2,1),(2,4,7))
    # 包括段落首块。排除首块会少计第 69 段起笔的“所以”。
    assert extra==[(204,"並不是",6),(215,"乃是",4),(230,"所以",12)]
    for k,r,l,mx,nties in [(2,2,0,0,0),(2,3,3,13,1),(2,32,59,13,2),
                          (3,3,3,8,2),(4,3,0,0,0)]:
        g,mat=align(q,s,k,r)
        best = max((u[0] for u in g),default=0)
        ties = [u for u in g if u[0]==best]
        print("宽度、最大间隔、正接法数、最高",k,r,len(g),ties)
        assert (len(g),best,len(ties))==(l,mx,nties)
    base,mat=align(q,s)
    print("匹配字串",[(i,sorted(mat[i][a])) for i,a in zip(loc,route)])
    assert mat[25][2]=={"究的"}
    assert (len(s),len(chunks(s)))==(296,33)
    ref=tk.encode(s,add_special_tokens=False)
    assert len(ref.ids)==200
    print("引文与连接处的坐标")
    for a,b in [(204,207),(208,213),(215,229),(230,232),(238,246),(247,254),(255,261),(268,275)]:
        hit = [i for i,(u,v) in enumerate(ref.offsets) if u<b and v>a]
        print((a,b),s[a:b],(hit[0],hit[-1]+1))
    # 只变一枚原生 token，全部字串得分保持原样。改写用于诊断，不宣布同义或逻辑真值。
    for a,z,t,addr in ((204,"並不是","也就是",141),(215,"乃是","也是",148),
                        (230,"所以","並且",156),(230,"所以","因為",156),(230,"所以","因此",156)):
        assert s[a:a+len(z)]==z
        new = s[:a]+t+s[a+len(z):]
        p,updated = align(q,new)
        enc = tk.encode(new,add_special_tokens=False)
        diff=[i for i,(v,w) in enumerate(zip(ref.ids,enc.ids,strict=True)) if v!=w]
        print(z,t,"仅改",diff,"所有候选得分相同",p==base,"矩阵相同",mat==updated)
        assert p==base and diff==[addr] and mat==updated
    assert align(q,s.replace("所以",""))[0]==base
    assert len(align(q,s.replace("，所需要的思想作用","所需要的思想作用"))[0])==5
    print("OK")


if __name__=="__main__":
    if not __debug__ or len(argv)>3:
        raise SystemExit(__doc__)
    html=Path(argv[1]) if len(argv)>1 else Path(gettempdir())/"openo1_theory_huwen_20261219.html"
    check(*anthology(html),Tokenizer.from_file(str(checked(Path(argv[2]) if len(argv)>2 else TOK,2))))
