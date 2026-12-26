"""Token costs of 19 historical phrase pairs, not an accuracy or equal-meaning test."""
from pathlib import Path
import argparse,hashlib,json,os,re,sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
import 读 as hot
DEFAULT=Path("D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json")


def main(args):
    path=HERE/"中英对照.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="e458725848a971c634669279bfb80eb8936333ebbab2d7198ef51f85f0c10d31"
    raw=json.loads(path.read_bytes())
    if args.reader=="qwen":
        os.environ["TOKENIZERS_PARALLELISM"]="false"
        from tokenizers import Tokenizer
        with args.qwen.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()=="fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
        tokenizer=Tokenizer.from_file(str(args.qwen))
        def count(text):
            return len(tokenizer.encode(text,add_special_tokens=False).ids)
    else:
        enc=hot.offline_encoding()
        def count(text):
            return len(enc.encode_ordinary(text))
    samples={name+str(i+1):(count(a),count(b)) for name,rows in raw.items()
             for i,(a,b) in enumerate(rows)}
    assert len(samples)==19
    a,b=map(sum,zip(*samples.values()))
    print(args.reader,"中文",a,"EN",b,f"-{(a-b)/a:.2%}",
          "EN shorter",sum(l>r for l,r in samples.values()),"/",len(samples),
          "others",{k:v for k,v in samples.items() if v[1]>=v[0]})
    # Compare conventions on the same 19 English drafts, not on sealed text.
    english=[s for pairs in raw.values() for _,s in pairs]
    for name,transform in [
        ("joined",lambda s:s.replace(" ","")),
        ("camel",lambda s:re.sub(r" +([a-z])",lambda m:m[1].upper(),s).replace(" ","")),
    ]:
        sizes=[count(transform(s)) for s in english]
        print(name,sum(sizes),f"{sum(sizes)/b-1:+.2%}","shorter",
              sum(x<y for x,(_,y) in zip(sizes,samples.values(),strict=True)))
    if args.detail:
        print(samples)


if __name__=="__main__":
    assert __debug__
    cli=argparse.ArgumentParser()
    cli.add_argument("reader",choices=["o200k_base","qwen"])
    cli.add_argument("--qwen",type=Path,default=DEFAULT)
    cli.add_argument("--detail",action="store_true")
    main(cli.parse_args())
