"""Check whether the changing evidence roles can be localized to native token positions."""
from check_roles import read, verify
from pathlib import Path
from itertools import permutations
import argparse, hashlib, json, os, re
os.environ["TOKENIZERS_PARALLELISM"]="false"
from tokenizers import Tokenizer


def direct(versions,answers,places):
    n=len(places)
    assert n<=12
    def loses(s):
        loss=0
        for trial,reply in zip(versions,answers):
            if all(versions[0][p]==trial[p] for k,p in enumerate(places) if s&(1<<k)):
                for k,(a,b) in enumerate(zip(answers[0],reply)):
                    if a!=b: loss |= 1<<k
        return loss
    err=[loses(m) for m in range(1<<n)]
    assert err[-1]==0
    summaries=[]
    for q in range(16):
        choices=[]
        contribution=[0]*n
        for m,lost in enumerate(err):
            if q&lost:continue
            inside=[i for i in range(n) if m&(1<<i)]
            if all(q&err[m^(1<<i)] for i in inside):
                choices.append([places[i] for i in inside])
                for i in inside:
                    contribution[i]|=q&err[m^(1<<i)]
        summaries.append([choices,contribution])
    return summaries


def locate(t,s,order):
    e=t.encode(s,add_special_tokens=False)
    assert t.decode(e.ids,skip_special_tokens=False)==s
    nums=list(re.finditer(r"(?<=\$)\d+(?= million)",s))
    assert len(nums)==3
    own={}
    for i,m in zip(order,nums):
        for k,(a,b) in enumerate(e.offsets):
            if b>m.start() and a<m.end():
                assert k not in own
                own[k]=i
    return dict(text=s,ids=e.ids,offsets=e.offsets,
                original=[s[a:b] for a,b in e.offsets],owners=own)


def main():
    verify("词位前.json")
    verify("执行前.json")
    audit=read("用途核对.json")["gem"]
    obj=read("../同组子项/分类检验/hold.json")["2024-08.xlsx"]["sheets"]
    def fetch(tab,i):
        [entry]=[v[3] for v in obj[str(tab)]["rows"] if v[0]==i]
        return entry[0],entry[3]
    names,x=zip(*(fetch(7,k) for k in (121,122,139)))
    names2,y=zip(*(fetch(8,k) for k in (127,128,130)))
    assert names==names2 and x==(82,64,-7) and y==(93,76,53)
    perms=list(permutations(range(3)))
    results={}
    for k in ("dec","qwen","bloom","smol"):
        meta=read(f"../同组子项/执行/{k}/009.json")
        root=Path.home()/".cache/huggingface/hub" if k=="dec" else Path("D:/model/OpenO1")
        path=root/meta["revision"]/"tokenizer.json"
        with path.open('rb') as fp:
            assert hashlib.file_digest(fp,"sha256").hexdigest()==meta["tokenizer"]
        tok=Tokenizer.from_file(str(path))
        for back in (False,True):
            order=[2,1,0] if back else [0,1,2]
            obs=[]
            for p in perms:
                lines=[("An increase of $%d million was reported for %s."%(y[p[i]],names[i])
                        if back else "%s increased $%d million."%(names[i],y[p[i]])) for i in order]
                obs.append(locate(tok,"\n".join(lines),order))
            ref=obs[0]
            same=all(len(r["ids"])==len(ref["ids"]) and r["owners"]==ref["owners"]
                     and all(a==b or i in ref["owners"] for i,(a,b) in enumerate(zip(ref["ids"],r["ids"])))
                     for r in obs)
            points=[]
            if same:
                points=[p for p in sorted(ref["owners"]) if any(r["ids"][p]!=ref["ids"][p] for r in obs)]
            record=dict(tokenizer=meta["tokenizer"],aligned=same,changed=points,perms=perms,rows=obs,checks=[])
            for cond in (0,1):
                fits=[i for i,p in enumerate(perms) if not cond or (y[p[0]]>x[1])==(y[0]>x[1])]
                seq=[perms[i] for i in fits]
                ans=[[y[c]>x[0],y[a]>x[0],y[c]>x[1],b==1] for a,b,c in seq]
                by_field=direct(seq,ans,[0,1,2])
                assert [[[sum(1<<j for j in sms) for sms in groups],*effects] for groups,effects in by_field]==audit[cond]["answers"]
                packet=dict(fits=fits,by_field=by_field)
                if same:
                    bt=direct([obs[i]["ids"] for i in fits],ans,points)
                    packet["by_token"]=bt
                    steps=[[p,ref['owners'][p],ref['original'][p],[bt[u][1][i] for u in [1,3,7]]]
                           for i,p in enumerate(points)]
                    packet["steps"]=steps
                    if cond: print(k,int(back),steps)
                    for u in range(16):
                        assert all((bt[v][1][i]&u)&~role==0
                                   for i,role in enumerate(bt[u][1])
                                   for v in range(16) if v&u==u)
                else: print("unaligned",k,back)
                record["checks"].append(packet)
            results[k+(".back" if back else ".forward")]=record
        del tok
    return results


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    s=p.add_mutually_exclusive_group()
    s.add_argument("--out",type=Path)
    s.add_argument("--check",type=Path)
    a=p.parse_args()
    result=json.loads(json.dumps(main(),allow_nan=False))
    if a.out:
        with a.out.open("x",encoding="utf8") as fp:json.dump(result,fp,ensure_ascii=False,indent=1)
    if a.check: assert result==json.loads(a.check.read_bytes())
