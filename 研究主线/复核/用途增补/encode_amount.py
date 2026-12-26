"""Expose only amount encodings and the already fixed numeric test design to a reader."""
from check_roles import verify,read
from pathlib import Path
import argparse, os, hashlib, json
os.environ["TOKENIZERS_PARALLELISM"]="false"
from tokenizers import Tokenizer


def encode():
    verify("词位前.json")
    raw=read("inputs.json")
    known=sorted({v for _,_,values in raw for v in values})
    out={"value":{str(n):[n] for n in known},
         "char":{str(n):list(map(ord,str(n))) for n in known}}
    for k in ("dec","qwen","bloom","smol"):
        meta=read(f"../同组子项/执行/{k}/009.json")
        root=Path.home()/".cache/huggingface/hub" if k=="dec" else Path("D:/model/OpenO1")
        path=root/meta["revision"]/"tokenizer.json"
        with path.open('rb') as f: assert hashlib.file_digest(f,"sha256").hexdigest()==meta["tokenizer"]
        tok=Tokenizer.from_file(str(path))
        out[k]={}
        for n in known:
            ids=tok.encode(str(n),add_special_tokens=False).ids
            assert tok.decode(ids,skip_special_tokens=False)==str(n)
            out[k][str(n)]=ids
        del tok
    for k,unit in out.items():
        assert len(set(tuple(x) for x in unit.values()))==len(known)
        print(k,len(known),max(map(len,unit.values())))
    return out


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    s=p.add_mutually_exclusive_group(required=True)
    s.add_argument("--out",type=Path)
    s.add_argument("--check",type=Path)
    args=p.parse_args()
    result=encode()
    if args.out:
        with args.out.open("x",encoding="utf8") as f:json.dump(result,f,ensure_ascii=False)
    else:assert result==json.loads(args.check.read_bytes())
