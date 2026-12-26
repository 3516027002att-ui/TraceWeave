"""固定解释、有限改写与 Qwen 原生词位。只用本地分词器，不做前向和生成。"""
from collections import Counter
from itertools import product, combinations
from pathlib import Path
import hashlib
import re
import json
import sys

HERE=Path(__file__).resolve().parent
D=HERE.parent/"立论与回顾"
TK=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json')
TRIGGERS=["暂停","超时"]
EFFECTS=["刷新个人纪录","保存比赛录像"]
# 固定状态顺序。前两项表示是否发生，后三项表示是否允许。
STATES=list(product([0,1],repeat=5))


def pairs(s):
    # 仅核本组模板。直接从前文恢复两对，不依赖后句是否匹配。
    x=re.fullmatch(r"(.{2})或(.{2})都不能上榜。(.{2})不能(.{6})，(.{2})不能(.{6})。",s)
    assert x and x[1]==x[3] and x[2]==x[5]
    return {(x[3],x[4]),(x[5],x[6])}


def text(h,a,b):
    base=f"暂停或超时都不能上榜。暂停不能{EFFECTS[h]}，超时不能{EFFECTS[1-h]}。"
    last=f"{TRIGGERS[a]}就不能上榜，也不能{EFFECTS[b]}。"
    return base,last


def case(h,a,b,tk):
    base,last=text(h,a,b)
    s=base+last
    enc=tk.encode(s,add_special_tokens=False)
    assert tk.decode(enc.ids,skip_special_tokens=False)==s
    pieces=[s[i:j]for i,j in enc.offsets]
    assert len(s)==51 and len(pieces)==27 and pieces[18]==TRIGGERS[a]
    assert "".join(pieces[23:26])==EFFECTS[b] and "".join(pieces[:18])==base
    def ok(x):
        p,t,l,r,v=x
        B=(r,v)
        return not ((p or t) and l or p and B[h] or t and B[1-h])
    allowed=[x for x in STATES if ok(x)]
    assert not any(x[a] and x[2] for x in allowed)
    gone=[list(x) for x in allowed if x[a] and x[3+b]]
    assert len(gone) in (0,1)
    y=int(bool(gone))
    direct=int((last[:2],last[-7:-1]) not in pairs(base))
    assert direct==y==h^a^b
    return dict(h=h,a=a,b=b,base=base,last=last,tokens=enc.ids,pieces=pieces,
                old_states=len(allowed),now_excluded=gone,added=y)


def run():
    import psutil
    assert psutil.virtual_memory().available>3150*2**20
    from tokenizers import Tokenizer
    h=hashlib.sha256(TK.read_bytes()).hexdigest()
    assert json.loads((D/'原生词核对.json').read_bytes())['qwen']['tokenizer']==h
    tk=Tokenizer.from_file(str(TK))
    cases=[case(*bits,tk)for bits in product((0,1),repeat=3)]
    by=lambda r,k:tuple(r[x]for x in k)
    def balance(k):
        count=Counter((by(r,k),r["added"])for r in cases)
        assert len(count)==2**(len(k)+1) and len(set(count.values()))==1
        return next(iter(count.values()))
    groups={''.join(k):balance(k)for i in (1,2)for k in combinations("hab",i)}
    changed={}
    for part in 'hab':
        masks=set()
        others='hab'.replace(part,'')
        for u,v in combinations(cases,2):
            if by(u,others)!=by(v,others):continue
            assert u["added"]!=v["added"]
            masks.add(tuple(i for i,(x,y)in enumerate(zip(u["tokens"],v["tokens"],strict=True))if x!=y))
            if part=='h':assert Counter(u["tokens"])==Counter(v["tokens"])
            if part=='b':assert u["tokens"][:23]==v["tokens"][:23]
        assert len(masks)==1
        changed[part]=list(masks.pop())
    assert changed==dict(h=[8,9,10,14,15,16],a=[18],b=[23,24,25])
    # 对一份版本，比较 token ID 固定读取集合是否保证确定新增标签。
    # 单独反转每因素都翻转标签，且三类位置互不相交，各须至少取一枚。
    minimal=[list(t) for t in product(*changed.values())]
    for i,j,k in minimal:
        table={tuple(r["tokens"][m] for m in (i,j,k)):r['added'] for r in cases}
        assert len(table)==8
    # 旧提示与麦迪逊段只核词片，不能从位置推出语义。
    other={}
    for label,t in [("原提示","因为暂停时间，所以无法上榜，想上榜就别暂停时间"),
                    ("第6段",json.loads((D/'second.json').read_bytes())["6"])]:
        e=tk.encode(t,add_special_tokens=False)
        assert tk.decode(e.ids,skip_special_tokens=False)==t
        pieces=[[i,t[a:b],a,b] for i,(a,b) in enumerate(e.offsets) if label=="原提示" or a<70]
        other[label]=dict(n=len(e.ids),start=pieces)
    assert len(other['第6段']['start'])==17
    return dict(tokenizer=h,states=["暂停","超时","上榜","刷新个人纪录","保存比赛录像"],
                cases=cases,changed=changed,counts_per_label_per_group=groups,
                minimal_id_sets=minimal,addresses=other)


if __name__=="__main__":
    assert __debug__
    out=run()
    path=HERE/"条件和后果.json"
    if "--check" in sys.argv:
        assert out==json.loads(path.read_bytes())
    else:
        with path.open("x",encoding="utf8")as f:
            json.dump(out,f,ensure_ascii=False,indent=1)
            f.write("\n")
    print([(r["h"],r["a"],r["b"],r["added"],r["now_excluded"])for r in out["cases"]])
    print(out["changed"],len(out["minimal_id_sets"]))
