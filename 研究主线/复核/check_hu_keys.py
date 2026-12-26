"""同一开发稿上的结构对照。仅读稿 / 另核 Rmd 两种用法，未运行 R 或模型。
python -B -X utf8 check_hu_keys.py manuscript.pdf [manuscript.rmd]
沿用 trace_hu 的 NFKC、去页眉与正则项坐标。位置从 0 起，非模型 token。
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import re
from sys import argv

from trace_hu import INLINE, checked, hits, masked, pdf_text, words


def reports(s, text):
    """由复现最多的四个连续数字框架及后续两词分类。不预给名称、常数和段落。"""
    numbers = [j for j,v in enumerate(text) if v == "#"]
    motifs = defaultdict(list)
    for a,b,c,d in zip(numbers, numbers[1:], numbers[2:], numbers[3:]):
        if a and text[a-1] != "#" and b-a in (1,2) and c == b+2 and d == c+1:
            motifs[s[b],s[b+1]].append((a,b,c,d))
    key, = [k for k,v in motifs.items() if len(v) == max(map(len,motifs.values()))]
    table = motifs[key]
    followers = defaultdict(set)
    for a,b,c,d in table:
        for j in range(d+1,min(d+5,len(s)-2)):
            if text[j] == "#" and s[j+1].isalpha() and s[j+2].isalpha():
                followers[s[j+1],s[j+2]].add(a)
    tag, = [k for k,v in followers.items() if len(v) == max(map(len,followers.values()))]
    part = [r for r in table if r[0] not in followers[tag]]
    print("文内格式",len(numbers),key,len(table),tag,len(followers[tag]),"另组",len(part))
    return table,part


def frames(text):
    g = defaultdict(set)
    for i in range(1,len(text)-1):
        if all(k.isalpha() for k in text[i-1:i+2]):
            g[text[i-1],text[i+1]].add(text[i])
    return sorted({tuple(sorted(V)) for V in g.values() if len(V)>=2})


def locate(text,rows,V,width):
    return tuple(next((i for i in range(a-1,max(-1,a-width-1),-1) if text[i] in V),-1)
                 for a,_,_,_ in rows)


def decode(text,loc):
    return tuple(text[i] if i>=0 else None for i in loc)


def canonical(seq):
    return tuple(seq.index(z) for z in seq)


def propose(text,rows,width):
    """给定数字落点，但作者的角色、轴数、值名、条件来源均不输入。最多找三项。"""
    candidates = frames(text)
    data, where = {}, {}
    for v in candidates:
        if len(v)>4:
            continue
        pos = locate(text,rows,v,width)
        p = decode(text,pos)
        hist = Counter(p)
        if min(hist[z] for z in v) >= 2:
            data[v],where[v] = p,pos
    shortest = []
    for k in range(1,4):
        for K in combinations(data,k):
            if len(set(zip(*(data[v] for v in K)))) == len(rows):
                shortest.append(K)
        if shortest:
            break
    print("词组、过筛、最短组成",len(candidates),len(data),k,len(shortest))
    costs = Counter(len(set().union(*(set(where[v])-{-1} for v in K))) for K in shortest)
    partitions = Counter(tuple(sorted(canonical(data[v]) for v in K)) for K in shortest)
    print("不同回读字位数",sorted(costs.items()),"按分组去重",sorted(partitions.values()))
    for v in sorted({v for K in shortest for v in K}):
        print(v,where[v])
    print("全部最短选择",shortest)
    return data,where,shortest,partitions,costs


def sources(file,s,mask):
    """独立读 Rmd 的 HDI、原数字或变量、变量定义。全稿只支持本修订的表达式。"""
    src = [""]+checked(file,0).read_text(encoding="utf8").splitlines()
    assignments = defaultdict(list)
    for n,line in enumerate(src):
        m = re.match(r"^(\w+) <- ",line)
        if m:
            assignments[m[1]].append(n)

    def resolve(name,ln):
        t, = [j for j in assignments[name] if j<ln]
        rhs = src[t].split(" <- ")[1]
        direct = re.search(r"(\w+)\$(Median|CI_low|CI_high)\[(.+?)\]",rhs)
        if direct:
            db,stat,conds = direct.groups()
            a,b = conds.split(" & ")
            val, = re.findall(r"(\w+)\$Valence == '(\w+)'",a)
            ctrl, = re.findall(r"(\w+)\$(Match|params) == '([^']+)'",b)
            assert ctrl[0] == db
            identity,match = None,ctrl[2] if ctrl[1]=="Match" else None
            return db,stat,val[1].lower(),identity,match,t,(val[0]!=db)
        pipe = re.match(r'(\w+) %>% dplyr::filter\(Parameter == "(\w+)_(\w+)"\) %>% '
                        r'dplyr::select\((Median|CI_low|CI_high)\)',rhs)
        db,v,i,stat = pipe.groups()
        assert db in ("df_exp4a_sdt_hdi","df_exp4a_rt1_hdi")
        match = None
        if db=="df_exp4a_rt1_hdi":
            assert src[1428].startswith(db+" <- ") and "filter(Match == 'M')" in src[1432]
            match = "M"
        return db,stat,v.lower(),i.lower(),match,t,False

    checks, embedded, conflicts,sites = [],[],[],[]
    for n,line in enumerate(src):
        if "HDI" not in line and not INLINE.search(line):
            continue
        clean = re.sub(r"\\@ref\([^)]+\)","0",line).replace("mean_{diff}","meandiff")
        raw = words(clean)
        pat = masked(raw)
        for j in range(1,len(raw)-3):
            if raw[j:j+2] != ["95","hdi"]:
                continue
            # 数值全遮，按相邻十项校对。禁止拿 Rmd 的行号去成稿指定页面。
            start = max(0,j-10)
            pos, = [k+j-start for k in hits(mask,pat[start:j+11])]
            jj = j-1-int(raw[j-1].isalpha())
            loc = (pos+jj-j,pos,pos+2,pos+3)
            checks.append(loc)
            terms = [raw[k] for k in (jj,j+2,j+3)]
            if not any(x.startswith("@@") for x in terms):
                assert terms == [s[x] for x in (loc[0],loc[2],loc[3])]
                continue
            assert all(x.startswith("@@") for x in terms)
            refs = [resolve(v[2:-2],n) for v in terms]
            assert [r[1] for r in refs] == ["Median","CI_low","CI_high"]
            # 仅分组为同名标签。六处下界交叉用表不能作为相同取数过程的证据。
            (db,vl,ident,mat), = {(r[0],*r[2:5]) for r in refs}
            sites.extend(t[2:-2] for t in terms)
            conflicts.extend(r[5] for r in refs if r[6])
            embedded.append((loc,db,(vl,ident,mat)))
    assert Counter(sites) == Counter(v.lower() for line in src for v in INLINE.findall(line))
    assert len(set(sites)) == 51 and conflicts == [612,616,620,633,637,641]
    print("核验范围",len(checks),len(embedded),len(sites),"跨表下界",conflicts)
    return checks,embedded


def audit(data,keys,records):
    edges = [[] for _ in range(3)]
    for i,j in combinations(range(len(records)),2):
        if records[i][1]!=records[j][1]:
            continue
        changed = [k for k,(a,b) in enumerate(zip(records[i][2],records[j][2])) if a!=b]
        if len(changed)==1:
            edges[changed[0]].append((i,j))
    assert [len(e) for e in edges]==[13,4,3]
    choices = []
    for k in range(len(edges)):
        choices.append([v for v,p in data.items()
                        if all((p[i]!=p[j])==(k==t) for t,e in enumerate(edges) for i,j in e)])
    both = [h for h in product(*choices) if tuple(sorted(h)) in keys]
    print("单因素配对",list(map(len,edges)),"全部通过的候选",choices)
    print("同时通过两步",both)
    assert list(map(len,choices))==[2,2,4] and len(both)==2
    return both


def pair_delta(a,b):
    return sum((a[i]==a[j])!=(b[i]==b[j]) for i,j in combinations(range(len(a)),2))


def swaps(text,rows,data,where,keys,width):
    # 无需源码，先比较最短选择中分组碰巧相同的词组。原文和候选地址均不改。
    kinds = defaultdict(list)
    for v in sorted(set().union(*map(set,keys))):
        kinds[canonical(data[v])].append(v)
    twins, = [lst for lst in kinds.values() if len(lst)>1]
    V,W = twins
    assert canonical(data[V])==canonical(data[W])
    print("同一划分",twins)
    proposals = set()
    for v in twins:
        for j in range(1,len(rows)):
            p,q = where[v][j-1:j+1]
            if min(p,q)<1 or text[p]==text[q]:
                continue
            if (text[p-1],text[p+1])==(text[q-1],text[q+1]):
                proposals.add((j-1,j,p,q))
    result = []
    for i,j,p,q in sorted(proposals):
        x = list(text)
        x[p],x[q] = x[q],x[p]
        rec = []
        for v in twins:
            desired = list(data[v])
            desired[i],desired[j] = desired[j],desired[i]
            obs = decode(x,locate(x,rows,v,width))
            rec.append((sum(a!=b for a,b in zip(obs,desired)),pair_delta(obs,desired)))
        print((i,j,p,q),text[p],text[q],rec)
        result.append(tuple(rec))
    assert Counter(result) == Counter({((0,0),(1,13)):4,((0,0),(0,0)):5})
    return twins


def freeze(text,rows,data,where,twins,width):
    """一项词序列替换。分别重查最近词、重读先前已提交的位置。"""
    V,W = twins
    # 两套不同的读词位置在原文上诱导了一个双射，无需用 Rmd 命名类别。
    pairs = set(zip(data[V],data[W]))
    assert len(pairs)==len(set(data[V]))==len(set(data[W]))
    code = dict(pairs)
    (a,b), = [(x,y) for x,y in pairs if x!=y]
    assert (a,b)==("good","the") and code["neutral"]=="neutral"
    reselected, frozen = [], []
    addresses = set(where[W])
    for i,z in enumerate(data[V]):
        if z!=a:
            continue
        p,q = where[V][i],where[W][i]
        assert p not in addresses and text[q]==b
        changed = list(text)
        changed[p] = "neutral"
        assert decode(changed,where[W])==data[W]  # 不止当前项，整套回读均不变
        hits = []
        for v in twins:
            t = locate(changed,rows,v,width)[i]
            assert t>=0
            hits.append((t,changed[t],changed[where[v][i]]))
        assert hits[0]==(p,"neutral","neutral")
        reselected.append(hits[1][1]==code["neutral"])
        frozen.append(hits[1][2]==code["neutral"])
        print("单换",i,p,q,"重选地址、重选值、原址值",hits)
        assert hits[1]==((q,b,b) if i==13 else (p,"neutral",b))
    assert (len(reselected),sum(reselected),sum(frozen))==(7,6,0)
    print("换词、另一组重选跟随、原址跟随",len(reselected),sum(reselected),sum(frozen))


def main():
    s = words(pdf_text(Path(argv[1])))
    mask = masked(s)
    table,rows = reports(s,mask)
    width = 96
    data,where,keys,parts,costs = propose(mask,rows,width)
    assert len(s)==10014 and len(table)==44 and len(rows)==17
    assert len(data)==58 and len(keys)==12 and sorted(parts.values())==[2]*6
    assert min(costs)==24 and costs[24]==4
    twins = swaps(mask,rows,data,where,keys,width)
    freeze(mask,rows,data,where,twins,width)
    if len(argv)==3:
        check,embedded = sources(Path(argv[2]),s,mask)
        assert check==table and rows==[e[0] for e in embedded]
        passed = audit(data,keys,embedded)
        assert [k[0] for k in passed]==twins
        print("经源文件限定后，仍有两个全同分组")
    print("OK")


if __name__=="__main__":
    if not __debug__ or len(argv) not in (2,3):
        raise SystemExit(__doc__)
    main()
