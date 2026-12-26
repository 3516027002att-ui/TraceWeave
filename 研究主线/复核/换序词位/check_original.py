"""在四份页段的完整原生切分中，核对两组相邻逆序及各自可替换的词。"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tokenizers import Tokenizer
import tokenizers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[0:0] = [str(ROOT / "相邻限定"), str(ROOT)]
from prepare_second import reports
from prepare import GRADE, TOKEN
from four_readers import FOLDERS


def read(f):
    return json.loads(f.read_bytes())


def registry():
    prev = ROOT / "遮住等级"
    m = read(prev / "核对.json")
    m_add = m["sources"].copy()
    for k, z in m["res"]["a"]["LR"]["rows"].items():
        m_add[k] = [z["section"], z["at"], z["at"]+len(z["term"]), z["term"]]
    j = read(ROOT / "相邻限定" / "核对.json")
    [water] = j["report"]["a"]["gap"]["equal"]["reverse"]
    return [
        ("battery", read(prev / "共同复核.json")["items"], m_add),
        ("flood", water["sequence"], j["registry"]),
    ]


def inspect(tk, name, origin, data):
    page, i, j, label = origin[name]
    s = data[name[0]][page]
    match = GRADE.match(s, i)
    assert match and match.end() == j and s[i:j] == label
    e = tk.encode(s, add_special_tokens=False)
    assert tk.decode(e.ids, skip_special_tokens=False) == s
    part = [k for k,(a,b) in enumerate(e.offsets) if a < j and i < b]
    k, last = part
    assert e.offsets[k][0] == i and e.offsets[last][1] == j
    word, rest = label.split()
    assert word in ("high","medium") and rest == "confidence"
    prefix, suffix = s[:i], s[i+len(word):]
    edits = {}
    for new in ("low", "medium", "high"):
        amended = prefix + new + suffix
        other = tk.encode(amended, add_special_tokens=False)
        assert tk.decode(other.ids, skip_special_tokens=False) == amended
        changes = [a for a,(u,v) in enumerate(zip(e.ids,other.ids,strict=True)) if u!=v]
        assert changes == ([] if new==word else [k])
        edits[new] = other.ids[k]
    assert e.tokens[k-1] == "Ġ(" and e.tokens[last] == "Ġconfidence"
    assert e.tokens[last+1] in (").", "),")
    return dict(code=name, unit=page, label=label, char=[i,j], token=[k,last+1],
                n=len(e.ids), text=hashlib.sha256(s.encode()).hexdigest(),
                prefix=e.tokens[k-1], after=e.tokens[last+1], edits=edits)


def check(src, tokenizer):
    tk = Tokenizer.from_file(str(tokenizer))
    data = dict(reports(src))
    out = dict(tokenizers=tokenizers.__version__,
               tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    print(out)
    for topic, order, keys in registry():
        (A, x, y, D), (x2, B, C, y2) = order
        assert (x, y) == (x2, y2)
        names = [A,x,B,C,y,D]
        marks = [inspect(tk, n, keys, data) for n in names]
        assert [v["label"].split()[0] for v in marks] == ["high","medium","medium"]*2
        slots = []
        for left, right in ((0,1),(1,2),(3,4),(4,5)):
            u,v=marks[left],marks[right]
            assert u["unit"] == v["unit"] and names[left][0]==names[right][0]
            s=data[names[left][0]][u["unit"]]
            a,b=u["char"][1]+3,v["char"][0]-2
            assert s[a-3:a]=="). " and s[b:b+2]==" ("
            body=s[a:b]
            assert not GRADE.search(body)
            t=tk.encode(s,add_special_tokens=False)
            l,r=u["token"][1]+1,v["token"][0]-1
            assert tk.decode(t.ids[l:r],skip_special_tokens=False)==" "+body
            digest=hashlib.sha256(body.encode()).hexdigest()
            slots.append(dict(char=[a,b],token=[l,r],words=len(TOKEN.findall(body)),
                              clause=digest,grade_right=v["token"][0],
                              end=v["after"],term=body[-26:]))
        assert slots[0]["clause"]==slots[3]["clause"]
        assert slots[1]["clause"]==slots[2]["clause"]
        assert slots[0]["clause"]!=slots[1]["clause"]
        out[topic] = dict(labels=marks, spans=slots)
        print(topic, [(x["code"],x["unit"],x["char"],x["token"]) for x in marks])
        print([(x["words"],x["token"],x["grade_right"],x["end"]) for x in slots])
    return out


if __name__ == "__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--tokenizer",type=Path,default=Path("D:/model/OpenO1") / FOLDERS["qwen"] / "tokenizer.json")
    p.add_argument("--check",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    out=check(a.source,a.tokenizer)
    if a.out:
        with a.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:
        assert out==read(a.check)
