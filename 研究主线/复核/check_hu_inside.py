"""从开发稿内的重复词对、下标减式与成组词提出核查，再核对补充说明。
python -B -X utf8 check_hu_inside.py paper.pdf [paper.rmd general_method.rmd suppl.rmd [tokenizer.json]]
不执行原作者代码。定位与语义判断分开。只给 PDF 时无需模型或分词器。
"""
from collections import defaultdict, Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import re
from sys import argv

import fitz
from check_hu import checked
from check_hu_roles import read, rectangle

WORD = re.compile("[a-z]+")
EXPERIMENT = re.compile(r"\b(?:experiment|study)\s+(\d+[a-z])\b", re.I)
PAREN = re.compile(r"\(([a-z]+)\)")
TAG = re.compile(r"\(([A-Z])\)")
SUPPL = "712ac6110f097fd100409ac0c9d51ac57b2d15d9f34f815115c218f7b3b116ba"
METHOD = "ddf164660a48ae3521e959fed50d1f8f2c01dafe3ed9d486ac1718ceb573f0c7"


def patterns(pages, role, show=True):
    groups = defaultdict(list)
    for n, p in pages.items():
        ms = list(PAREN.finditer(p.lower()))
        for left, right in zip(ms, ms[1:]):
            if left[1] != right[1] and right.start()-left.end() < 52:
                groups[left[1], right[1]].append((n, left, right))
    (pair, pos), = [(k, v) for k,v in groups.items() if len(v) > 1]
    # 各括号词对附近，取此前最后四个属于两个词组的词项。
    rows, tails = [], []
    for n, l, r in pos:
        p = pages[n]
        tagged = list(TAG.finditer(p,0,l.start()))[-1]
        tag = tagged[1]
        terms = [w for w in WORD.finditer(p.lower(), tagged.end(), r.start()) if w[0] in role]
        a,b,c,d = [w[0] for w in terms[-4:]]
        assert terms[-2].end() <= l.start() < terms[-1].start()
        assert role[a] == role[b] != role[c] == role[d] and a != b and c != d
        end = re.search(r"[;.]",p[r.end():])
        stop = r.end()+end.start() if end else len(p)
        tails.append(list(WORD.finditer(p.lower(),r.end(),stop)))
        rows.append((n,tag,(a,b),(c,d)))
    common = []
    for cols in zip(*tails):
        if len({x[0] for x in cols})>1:
            break
        common.append(cols[0][0])
    if show:
        print("重复括号词",pair, "四词",rows,"共同后缀",common)
    return rows, tails, common


def follow(pages, role, common, hide, width, headers=False):
    occ = defaultdict(list)
    last = None
    for n,p in pages.items():
        if n in hide:
            continue
        hdr = re.match(r"PRIORITIZATION OF GOOD SELF \d+ ",p)
        start = hdr.end() if not headers and hdr else 0
        words = list(WORD.finditer(p.lower(),start))
        exp = list(EXPERIMENT.finditer(p,start))
        for i, m in enumerate(words):
            if m[0] not in common:
                continue
            tags = [a for a in words[max(0,i-width):i] if a[0] in role]
            if len({role[z[0]] for z in tags})!=2:
                continue
            label = next((e[1] for e in reversed(exp) if e.end() <= m.start()),last)
            prev = tags[-1]
            occ[m[0]].append((label,role[prev[0]],n,m.start(),prev.start(),prev[0]))
        if exp:
            last=exp[-1][1]
    scores = {}
    for v in common:
        rows = occ[v]
        counts = Counter(x[:2] for x in rows)
        labels = {e for e,t in counts if e}
        score = max([F(2*min(counts[a,0],counts[b,1]),len(rows))
                     for a,b in permutations(labels,2)]+[F(0)])
        scores[v] = score
    return scores,occ


def formula(pages, terms, role):
    # 只按下标得到一项固定、两项相减，再按页内顺序回到邻近的实验指称。
    out = defaultdict(list)
    for n in sorted({e[0] for e in terms}):
        ms = [m.start() for m in re.finditer("−", pages[n])]
        ops = [e for e in terms if e[0] == n]
        for pos,(_,u,a,b) in zip(ms,ops,strict=True):
            labels = EXPERIMENT.findall(pages[n][:pos])
            if labels:
                assert role[a]==role[b]!=role[u]
                out[labels[-1]].append((u,a,b))
    return out


def find(pdf):
    with fitz.open(checked(pdf, 1)) as doc:
        pages, terms, _ = read(doc)
    (_,_,cells), = rectangle(pages)
    role = {x:i for i,g in enumerate(zip(*cells)) for x in g}
    rows, tails, common = patterns(pages,role)
    hide = {a[0] for a in rows}
    scores, occ = follow(pages,role,common,hide,20)
    winner, = [k for k in scores if scores[k]==max(scores.values())]
    print("共同后缀分数",[(v,str(s),len(occ[v])) for v,s in scores.items()])
    print("正文回查",winner,occ[winner])
    variants = {}
    for width,headers in [(8,False),(12,False),(16,False),(20,True),(28,False),(36,False)]:
        sc,hit = follow(pages,role,common,hide,width,headers)
        variants[width, headers]=(len(hit[winner]), sc[winner], [v for v in sc if sc[v]==max(sc.values())])
    print("宽度与是否保留页眉",variants)
    ops = formula(pages,terms,role)
    print("有实验指称的减式",dict(ops))
    claims = []
    for (page,tag,ab,cd),tail in zip(rows,tails,strict=True):
        match, = [lab for lab,row in ops.items() if all((x,*ab) in row for x in cd)]
        pos=tail[common.index(winner)].start()
        claims.append((tag,match,role[ab[0]],role[cd[0]],pos))
    print("按减式接到实验，暂不使用待查词",claims)
    return pages,role,claims,occ[winner],winner,variants


def variants_at_one_place(pages,role):
    """全组交集、逐处发起与整段差异。列出否定和同义替换的限制。"""
    changes = ["were presented inside", "were presented outside", "were presented within",
               "were not presented inside", "appeared in"]
    ref = None
    for after in changes:
        edited={**pages,24:pages[24].replace(changes[0],after,1)}
        rows,tails,common=patterns(edited,role,False)
        phrases=[tuple(w[0] for w in t) for t in tails]
        words=sorted({w for p in phrases for w in p})
        sc,hits=follow(edited,role,words,{x[0] for x in rows},20)
        key=sorted(words,key=lambda w:(-sc[w],-len(hits[w]),w))[0]
        print(after,"共同起笔",common,"合并首选",key,"命中数",sum(key in p for p in phrases),
              "整段另查",sum(p!=phrases[-1] for p in phrases))
        if ref is None:
            ref=phrases
        assert phrases[1:]==ref[1:] and len(set(ref))==1
        assert key=="inside" and sum(key in p for p in phrases[1:])==3
        assert (key in phrases[0])==(after==changes[0] or "not" in after)
        assert (key in common)==(after==changes[0])
    # 全组统一换一种近义表述，原来那条依靠共同词的回查就不能复用。
    edited={**pages,24:pages[24].replace(changes[0],changes[2])}
    rows,tails,common=patterns(edited,role,False)
    sc,hits=follow(edited,role,common,{x[0] for x in rows},20)
    print("全改 within",[(w,str(sc[w]),len(hits[w])) for w in common])
    assert "inside" not in common and sc["within"]==0


def check_pdf(pages, role, claims, found, winner, variants):
    assert winner=="inside"
    assert [v[0] for v in variants.values()] == [4,6,8,10,11,12]
    assert all(v[2]==[winner] for v in variants.values())
    assert Counter(x[:3] for x in found) == {("4a",0,22):5, ("4b",1,23):5}
    assert [x[:4] for x in claims] == [(k,"4a",0,1) for k in "EF"]+[(k,"4b",1,0) for k in "GH"]
    assert pages[22].count(winner)==pages[23].count(winner)==6
    print("未回取的位置",[(n,m.start()) for n in (22,23) for m in re.finditer(winner,pages[n])
          if (n,m.start()) not in {x[2:4] for x in found}])
    # 改为另一种位置词，只检验框架。移除一处词时，四处共同后缀提前终止。
    p=pages[24]
    q=p.replace("presented inside","presented outside",1)
    assert p.count("presented inside")==4 and re.sub("outside","inside",q)==p
    rows,tails,common=patterns({**pages,24:q},role)
    assert common==["were","presented"]
    variants_at_one_place(pages,role)
    # 只在甲乙两实验的共同重命名或整体互换中，检查满足哪些要求。
    for flip in (0,1):
        matched = sum((a^flip)==a for _,_,a,b,pos in claims)
        located = sum((a^flip)==b for _,_,a,b,pos in claims)
        print("交换实验配对",flip, "比较项与形状内物各自一致",matched,located)
        assert matched+located==4 and not matched*located


def verify(files, pages, claims, found, role):
    from tokenizers import Tokenizer
    from check_records import TOK
    from check_hu_display import source
    src,method,sup = map(Path,files[:3])
    def read_file(file, digest):
        b = file.read_bytes()
        assert sha256(b).hexdigest()==digest
        return [""]+b.decode("utf-8").splitlines()
    s = [""]+checked(src,0).read_text(encoding="utf8").splitlines()
    m,t = read_file(method,METHOD),read_file(sup,SUPPL)
    assert 'child = "general_method.rmd"' in s[221] and s[1918].count("presented inside")==4
    assert "labels of different moral characters in the shapes" in m[9]
    assert 'were presented within the shapes' in m[9]
    assert "in the shapes" in t[421] and "in the shapes" in t[423]
    # 只拿相应刺激段同一句中 middle 后的词，核到文字。没有实物或执行证据。
    extra={}
    for i,line in enumerate(t):
        if line.startswith("# Experiment "):
            lab=line.split()[2]
        if i and t[i-1].strip()=="### Stimuli" and "in the middle" in line:
            part=line.split("in the middle")[1].split(".")[0]
            words=[w for w in WORD.findall(part.lower()) if w in role]
            cl,={role[w] for w in words}
            extra[lab]=cl
            print("补充材料",i,lab,words)
    assert extra=={"4a":0,"4b":1}
    objs=source(src)
    for key,lab,changing,fixed,pos in claims:
        layout,name,code,signs=objs[3,key]
        assert lab in name and layout==1927
        assert extra[lab]==changing!=fixed
    assert all(extra[e]==a for e,a,*_ in found)
    # 另核有关图层的对象来源及活动筛选，不靠名称单独断定语义。
    for i,word in [(1272,"df_exp4a_sdt_m1_plot_diff"),(1541,"df_exp4a_m1_plot_rt_diff"),
                   (1748,"df_exp4b_sdt_m1_plot_diff"),(1883,"df_exp4b_m1_plot_rt_diff")]:
        assert word in s[i]
        key={1272:"F",1541:"E",1748:"H",1883:"G"}[i]
        assert s[i].startswith(objs[3,key][1]+" <-")
        if i<1700:
            assert "str_detect(term_diff" in s[i+1] and "!str_detect(term_diff, '_GB_|_BN')" in s[i+5]
        else:
            assert "str_detect(term_diff, '_SO_')" in s[i+1] and "!str_detect(term_diff, '_B')" in s[i+2]
    tk=Tokenizer.from_file(str(checked(Path(files[3]) if len(files)>3 else TOK,2)))
    for n, target in {9:[287],22:[73,232,478,547,630,665],23:[103,109,381,399,484,573],
                      24:[477,510,546,584]}.items():
        enc=tk.encode(pages[n],add_special_tokens=False)
        positions=[i for i,(a,b) in enumerate(enc.offsets) if pages[n][a:b].strip()=="inside"]
        assert positions==target and all(enc.ids[i]==4613 for i in positions)
        print(n,"原生 token",positions)
        if n==24:
            assert [enc.offsets[i][1]-6 for i in target]==[e[-1] for e in claims]
            q=pages[n].replace("presented inside","presented outside",1)
            change=tk.encode(q,add_special_tokens=False)
            diff=[i for i,(a,b) in enumerate(zip(enc.ids,change.ids,strict=True)) if a!=b]
            assert diff==[477]
            print("单改第 477 位后",len(enc.ids),len(change.ids),enc.ids[477],change.ids[477])


if __name__=="__main__":
    if not __debug__ or len(argv) not in (2,5,6):
        raise SystemExit(__doc__)
    pages,role,claims,found,winner,variants = find(Path(argv[1]))
    check_pdf(pages,role,claims,found,winner,variants)
    if len(argv)>2:
        verify(argv[2:],pages,claims,found,role)
    print("OK")
