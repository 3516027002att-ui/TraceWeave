"""从一份开发用 PDF 的正文提议引文、层级回指和使用位置。不读样例或参考图。
python -B -X utf8 trace_address.py [论文路径] [--json]
"""
import argparse
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import json
import re
import tempfile
from unicodedata import normalize
import fitz


ORD = "first second third fourth fifth".split()
O = "(?:"+"|".join(ORD)+")"
T = "(?:norm|rule|principle|assumption|hypothesis)"
DECL = re.compile(r"\b(?P<kind>"+T+r")\b[^:;.!?‘‘’’]{0,65}:\s*‘‘(?P<body>[^‘’]+?)’’",re.I)
OVERLAP = re.compile(r"(?="+DECL.pattern+r")",re.I)
REF = re.compile(
    r"\b(?P<left>this|(?:the )?"+O+r") (?:social )?(?P<kind>"+T+r") and "
    r"(?:the )?(?P<which>"+O+r") (?:clause|part) of (?:the )?(?P<parent>"+O+r") "
    r"(?:social )?(?P=kind)\s+(?P<verb>explain|support|contradict|motivate)\b",
    re.I)
# 放宽语义词仅用于提出候选，未覆盖引号嵌套、跨页句子、否定及并列作用域。


@dataclass(frozen=True,order=True)
class Span:
    page:int
    start:int
    end:int

    def read(self,pages):
        return pages[self.page-1][self.start:self.end]


@dataclass(frozen=True)
class Mention:
    kind:str
    name:Span
    body:Span


def read(path):
    assert sha256(path.read_bytes()).hexdigest()=="55b0b122a4a2b702b8214482e9f8fabf492c4ed50d6747a5de0c091eaa4d9f89"
    with fitz.open(path) as doc:
        return [" ".join(normalize("NFKC",t.get_text()).split()) for t in doc]


def parts(pages,body,comma=False):
    x=body.read(pages)
    pat=r"[^.!?;,]+" if comma else r"[^.!?;]+"
    output=[]
    for m in re.finditer(pat,x):
        t=m[0]
        if not t.strip():
            continue
        output.append(Span(body.page,body.start+m.start()+len(t)-len(t.lstrip()),
                           body.start+m.end()-len(t)+len(t.rstrip())))
    return output


def scan(pages,overlap=False):
    bank=[]
    uses=[]
    for i,text in enumerate(pages,1):
        for m in (OVERLAP if overlap else DECL).finditer(text):
            bank.append(Mention(m["kind"].lower(),Span(i,*m.span("kind")),Span(i,*m.span("body"))))
        for m in REF.finditer(text):
            uses.append((Span(i,*m.span()),m))
    return bank,uses


def find(pages):
    bank,uses=scan(pages)
    result=[]
    for join,m in uses:
        kind=m["kind"].lower()
        earlier=[x.body for x in bank if x.kind==kind and (x.body.page,x.body.end)<=(join.page,join.start)]
        index=lambda label:ORD.index(label.lower().split()[-1])
        a,b=index(m["parent"]),index(m["which"])
        left=earlier if m["left"].lower()=="this" else earlier[index(m["left"]):index(m["left"])+1]
        candidates=[]
        if a<len(earlier):
            for cut in (False,True):
                items=parts(pages,earlier[a],cut)
                if b<len(items):
                    candidates.append(("逗号也切" if cut else "按句切",items[b]))
        later=[(x.body,y) for y in earlier for x in bank if x.kind==kind and x.body>join
               and x.body.read(pages)==y.read(pages)]
        text=pages[join.page-1]
        out=re.match(r"\s*[^.?!]*[.?!]?",text[join.end:])
        result.append(dict(use=join,operation=m["verb"].lower(),output=Span(join.page,join.end,join.end+out.end()),
                           left=left,preferred=left[-1] if left else None,
                           ordinal=Span(join.page,*m.span("which")),parent_ordinal=Span(join.page,*m.span("parent")),
                           parent=earlier[a] if a<len(earlier) else None,parts=candidates,later=later,
                           status="局部候选" if left and candidates else "地址未解出"))
    return bank,result


def audit(pages):
    bank,rows=find(pages)
    assert len(rows)==1
    row=rows[0]
    chosen=row["preferred"]
    right=dict(row["parts"])["按句切"]
    # 下列断言只核对已读原稿中的开发预期，不参与 find。
    assert chosen.read(pages)=="Once a commodity, always a commodity."
    assert right.read(pages).startswith("When a service is offered for a price")
    assert dict(row["parts"])["逗号也切"].read(pages)=="accept it with restraint"
    assert row["later"]==[(bank[-1].body,chosen)] and len(row["left"])==3
    def edit(where,new):
        x=pages.copy()
        t=x[where.page-1]
        x[where.page-1]=t[:where.start]+new+t[where.end:]
        return x
    # 改词、换序、成对改、用序数消除近指、删除、不可满足地址。仅改当前这一处。
    first=parts(pages,row["parent"])[0]
    ordered=first.read(pages),right.read(pages)
    rev=edit(row["parent"],ordered[1]+". "+ordered[0]+".")
    for base in (pages,rev):
        for ind,word in enumerate(ORD[:2]):
            x=base.copy()
            n=row["ordinal"]
            x[n.page-1]=x[n.page-1][:n.start]+word+x[n.page-1][n.end:]
            test=find(x)[1]
            assert len(test)==1 and dict(test[0]["parts"])["按句切"].read(x)==ordered[ind^(base is rev)]
    j=row["use"]
    explicit=edit(j,j.read(pages).replace("This","The third"))
    row2=find(explicit)[1][0]
    assert len(row2["left"])==1 and row2["preferred"]==chosen
    assert not find(edit(j,"These norms explain"))[1]  # 语法覆盖空白，不能判未表达
    missing=find(edit(row["ordinal"],"fifth"))[1][0]
    assert missing["status"]=="地址未解出"
    # 对完全同义的局部语序改写，窄语法本身会漏掉表达。
    inverted=edit(j,"The second clause of the first norm and this norm explain")
    assert not find(inverted)[1]
    # 译为另一种计款约定的分号和逗号切分没有真值保证。
    return bank,row


# 第二版只增加语法覆盖，用同一引文发现程序。先列出每个复指，再尝试连接。
AD = re.compile(r"\b(?:(?:the )?(?P<part>"+O+r") (?:clause|part) of )?"
                r"(?:the )?(?P<which>this|"+O+r") (?:social )?(?P<kind>"+T+r")\b",re.I)
USE = re.compile(r"\s+(?:(?P<neg>do not|cannot|may not|may|could|can) )?"
                 r"(?P<verb>explain|support|contradict|motivate)\b(?P<out>[^.!?]+)",re.I)
PLURAL = re.compile(r"\b(?:these|those|both) (?:social )?"+T+r"s\b",re.I)
PRED = re.compile(r"\bwhen\b\s+[^,.!?;]+,\s*(?:buy|accept)\b",re.I)


def covered_laws(pages,x):
    # 一种局部判据。只有两句都有完整的条件与祈使动作时，才采用这项明确的分法。
    v=parts(pages,x)
    return v if len(v)>=2 and all(PRED.match(t.read(pages)) for t in v) else None


def selectors(pages):
    bank,_=scan(pages,overlap=True)
    requests=[]
    for i,text in enumerate(pages,1):
        for m in AD.finditer(text):
            point=Span(i,*m.span())
            options=list(dict.fromkeys(item.body for item in bank if item.kind==m["kind"].lower()
                     and (item.body.page,item.body.end)<=(i,m.start())))
            if m["which"].lower()!="this":
                k=ORD.index(m["which"].lower())
                options=options[k:k+1]
            if m["part"] is not None:
                k=ORD.index(m["part"].lower())
                options=[ranges[k] for z in options if (ranges:=covered_laws(pages,z)) and k<len(ranges)]
            requests.append((point,m["kind"].lower(),m["part"] is not None,options))
    return requests


def groups(pages):
    addresses=selectors(pages)
    output=[]
    for first,second in zip(addresses,addresses[1:]):
        l,r=first[0],second[0]
        if l.page!=r.page or first[1]!=second[1] or first[2]==second[2]:
            continue
        page=pages[l.page-1]
        if page[l.end:r.start].strip().lower()!="and":
            continue
        pred=USE.match(page,r.end)
        if not pred:
            continue
        x,y=(second,first) if first[2] else (first,second)
        mood=pred["neg"] or "未发现局部情态词"
        output.append(dict(whole=x[0],part=y[0],verb=Span(l.page,*pred.span("verb")),
                           mood=mood,target=Span(l.page,*pred.span("out")),whole_choices=x[3],part_choices=y[3],
                           pairs=[(a,b) for a in x[3] for b in y[3]],
                           has_candidates=bool(x[3] and y[3]),status="条件下的候选，须核作用域"))
    for i,t in enumerate(pages,1):
        for m in PLURAL.finditer(t):
            v=USE.match(t,m.end())
            if v:
                output.append(dict(unbound=Span(i,*m.span()),verb=Span(i,*v.span("verb")),
                                   target=Span(i,*v.span("out")),has_candidates=False,status="复数指代，集合未知"))
    return output


def words(x):
    skip=set("a the of at as is are for that in to it when always".split())
    return {("buy" if w=="bought" else w) for w in re.findall(r"\b[a-z]+\b",x.lower())} - skip


def overlap(pages,group):
    target=words(group["target"].read(pages))
    return [(tuple(sorted(words(w.read(pages)) & target)),
             tuple(sorted((words(w.read(pages))-words(p.read(pages))) & target)))
            for w,p in group["pairs"]]


def check_groups(pages,row):
    loc=row["use"]
    def replace(where,new):
        t=pages[where.page-1]
        x=pages.copy()
        x[where.page-1]=t[:where.start]+new+t[where.end:]
        return x
    def pair(text):
        g,=groups(text)
        if not g["has_candidates"]:
            return g,None
        return g,(g["whole_choices"][-1].read(text),g["part_choices"][0].read(text))
    s0,baseline=pair(pages)
    assert overlap(pages,s0)==[(("buy","price"),()),(("price",),()),(("commodity",),("commodity",))]
    assert len(s0["pairs"])==3
    assert baseline==(row["preferred"].read(pages),dict(row["parts"])["按句切"].read(pages))
    inv=replace(loc,"The second clause of the first norm and this norm explain")
    assert pair(inv)[1]==baseline
    negative=replace(loc,loc.read(pages).replace("explain","do not explain"))
    assert pair(negative)[0]["mood"]=="do not" and pair(negative)[1]==baseline
    explicit=replace(loc,loc.read(pages).replace("This","The third"))
    assert len(pair(explicit)[0]["pairs"])==1
    assert pair(replace(loc,"These norms explain"))[1] is None
    assert pair(replace(row["ordinal"],"fifth"))[1] is None
    # 改成第一款后，照字面输出，“买”的再次出现不能自动修回第二款。
    changed=replace(row["ordinal"],"first")
    g,new=pair(changed)
    assert new[1].startswith("When help") and "bought" in g["target"].read(changed)
    assert max(range(3),key=lambda i:len(overlap(changed,g)[i][1]))==0
    # 替换写法，只改变结语。目标指代未改，词面补充的收益可全部消失。
    out=s0["target"]
    paraphrase=replace(out," why parents continued picking children up late after withdrawal")
    gp,pr=pair(paraphrase)
    assert pr==baseline and all(not b for a,b in overlap(paraphrase,gp))
    # 合成带重复、漏引号、同义词和说话者的诊断。
    third=row["preferred"].read(pages)
    duplicate=replace(loc,"The rule book adds a norm: ‘‘"+third+"’’ "+loc.read(pages))
    assert len(find(duplicate)[1][0]["left"])==3
    rg,_=pair(duplicate)
    assert len(rg["pairs"])==4 and len(set(a.read(duplicate) for a,b in rg["pairs"]))==3
    missing=replace(row["parent"],"Help should be used with restraint. Priced services can be bought freely.")
    assert pair(missing)[1] is None
    # 这是新语法漏检与错认的反例，故意保留为回归项。
    swap=replace(Span(loc.page,loc.start,row["output"].end),
                 "The behavior in the final period can be explained by this norm and the second clause of the first norm.")
    assert not groups(swap)
    quotation=replace(loc,"A critic incorrectly claims that "+loc.read(pages).lower())
    assert pair(quotation)[1]==baseline and pair(quotation)[0]["mood"]==s0["mood"]
    return s0


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("pdf",nargs="?",type=Path,default=Path(tempfile.gettempdir())/"openo1_properfine_20261219.pdf")
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        ap.error("需启用断言")
    pages=read(args.pdf)
    bank,row=audit(pages)
    addressed=check_groups(pages,row)
    if args.json:
        print(json.dumps(dict(mentions=bank,use=row,composed=addressed),default=asdict,ensure_ascii=False,indent=2))
    else:
        for item in bank:
            print("引文候选",item.body,item.body.read(pages))
        print("用途",row["use"],row["use"].read(pages),row["output"].read(pages))
        print("近指候选",row["left"],"优先",row["preferred"])
        print("父项",row["parent"],"款序",row["ordinal"])
        for k,v in row["parts"]:
            print(k,v,v.read(pages))
        print("后文复现",row["later"])
        print("按句分款的换序、换款、换明指与悬空地址检查通过，倒装、泛指漏检。")
        print("第二版按角色连接，保留",len(addressed["pairs"]),"种接法。可交换列举顺序，能标注部分否定和指代未决。")
        print("被动改写仍漏检，换发言者仍无法由局部连接恢复归属。")
        print("每项与后文重合的词、扣除被点名条款后的重合",overlap(pages,addressed))
