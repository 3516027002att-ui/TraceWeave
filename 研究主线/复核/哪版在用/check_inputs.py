"""Validate raw source, selector placement, input balance, and exact target token intervals."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import hashlib
import json

ROOT=Path(__file__).resolve().parent
OLDER=ROOT.parent / "远近名称"
GOODS=ROOT.parent / "同组子项"
sys.path.insert(0,str(GOODS))
from verify_passes import read, sha, verify, cli, folder, Tokenizer, MODELS, np, base
SRC=ROOT/"输入/fresh.json"
HEAD=["Capital goods","Consumer goods"]
WORDS=["initial","revised"]
END="The recorded category is"


def selector(s):
    if s==4:
        return "The record does not specify which classification was used for this entry."
    keep=s%2
    mentioned=keep if s<2 else 1-keep
    act="used" if s<2 else "rejected and the other was used"
    return f"For this entry, the {WORDS[mentioned]} classification was {act}."


def fresh():
    verify(ROOT/"造输入前.json")
    verify(ROOT/"输入封存.json")
    docs=read(GOODS/"inputs.json")
    groups=read(GOODS/"groups.json")
    goal=[]
    for index,(m,version) in groups["index"].items():
        if version!="A" or m<"2025":
            continue
        text=docs[index]["text"].split("\n")
        for g in groups["months"][m]["groups"]:
            j=g["parent"]["id"]
            c=g["children"][0]
            assert c["id"]==j+1 and text[j+1].startswith(c["name"]+" ")
            goal.append((m,j,text[:j],text[j+1],c["name"]))
    batch=read(SRC)
    assert len(goal)==len(batch)==38 and list(batch)==[f"{n:03}" for n in range(38)]
    for key,(m,j,pre,item,name) in zip(batch,goal,strict=True):
        assert len(batch[key])==160
        for row,coords in zip(batch[key],product(range(2),range(2),range(2),range(2),range(5),range(2)),strict=True):
            month,parent,tag,p,text,a,b=row
            order,i,k,t,s,u=coords
            assert (month,parent,p)==(m,j,"") and tag=="".join(map(str,coords))
            lines=text.split("\n")
            assert len(lines)==j+5 and lines[:j]==pre and lines[-1]==END
            assert lines[j+order]=="Initial classification: "+HEAD[i]+"."
            assert lines[j+1-order]=="Revised classification: "+HEAD[k]+"."
            assert lines[j+2+t]==selector(s) and lines[j+3-t]==item
            if u:
                assert b==len(text) and text[a:b]=="is"
            else:
                assert text[a:b]==name and a==text.rindex("\n"+item+"\n")+1
    return batch


def encode(tk, row):
    m,j,tag,p,text,a,b=row
    native=tk.encode(text,add_special_tokens=False)
    ids=native.ids
    assert tk.decode(ids,skip_special_tokens=False)==text
    r=[t for t,(l,h) in enumerate(native.offsets) if h>a and l<b]
    assert r and r==list(range(r[0],r[-1]+1))
    l,w=r[0],r[-1]+1
    assert native.offsets[w-1][1]==b and not text[native.offsets[l][0]:a].strip()
    return ids[:w],l,w


def inspect(k,batch):
    tk_path=folder(k)/"tokenizer.json"
    tr=read(OLDER/f"执行/{k}/000.json")
    assert sha(tk_path)==tr["tokenizer"]
    tk=Tokenizer.from_file(str(tk_path))
    out=[]
    for g,rows in batch.items():
        seen=set()
        readings={}
        all_tokens=0
        repeated=Counter()
        for row in rows:
            ids,l,w=encode(tk,row)
            tag=row[2]
            o,i,b,t,s,u=tag
            h=hashlib.sha256()
            for n in ids:
                h.update(n.to_bytes(4,"little"))
                seen.add(h.digest())
            all_tokens+=w
            key=(o,t,s,u)
            key2=(o,i,b,t,u)
            # Across the four names, require identical prediction sites, suffix spans and length.
            assert readings.setdefault(key,(l,ids[l:]))==(l,ids[l:])
            if t=="1" and u=="0":
                assert readings.setdefault(key2,h.hexdigest())==h.hexdigest()
            repeated[h.digest()]+=1
        assert len(readings)==48
        assert Counter(repeated.values())=={1:120,5:8}
        out.append(dict(batch=g,month=rows[0][0],parent=rows[0][1],nodes=len(seen),naive=all_tokens,
                         unique=len(repeated),max_context=max(z[0]+len(z[1]) for z in readings.values() if isinstance(z,tuple))))
    print(k,len(out),sum(z["nodes"] for z in out),max(z["nodes"] for z in out),max(z["max_context"] for z in out))
    return out


def main():
    a=fresh()
    return {k:inspect(k,a) for k in MODELS}


if __name__=="__main__":
    cli(main)
