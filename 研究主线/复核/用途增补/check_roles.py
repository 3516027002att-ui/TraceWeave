"""Check joint evidence via counterexample differences, not by enumerating candidate evidence."""
import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads((HERE / p).read_bytes())


def verify(file):
    for item, signature in read(file)["files"].items():
        with (HERE/item).open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()==signature, item


def flags(x,y,restricted):
    # First list the feasible source identities assigned to A and C, then infer B.
    rows = []
    for a in range(3):
        if restricted and (y[a]<=x[1])!=(y[0]<=x[1]):
            continue
        for c in range(3):
            if a == c:
                continue
            b = 3-a-c
            change = (a!=0) + 2*(b!=1)+4*(c!=2)
            response = int(y[c]<=x[0])+2*(y[a]<=x[0])+4*(y[c]<=x[1])+8*(b!=1)
            rows.append((change,response))
    [truth]=[r for d,r in rows if not d]
    return [(d,r^truth) for d,r in rows]


def roles(rows, pos, q):
    # A witness for a specific consequence survives only if retaining the
    # complementary cells and this address rules out *all* changed consequences.
    claim = 0
    for diff,effect in rows:
        if diff&pos and effect&q:
            if not any(r&q and not (d & ~(diff^pos)) for d,r in rows):
                claim |= effect&q
    return claim


def covers(rows,q):
    # Build the transversal family by multiplying the alternative ways to block one bad record.
    work={0}
    for d,t in rows:
        if not t&q:
            continue
        work={old|p for old in work for p in (1,2,4) if d&p}
        work={s for s in work if not any(x!=s and x&s==x for x in work)}
    return sorted(work)


def eliminate(rows,pos,allowed):
    # Simultaneously remove every use that cannot be made irrelevant to pos
    # while the remaining catalogue is available.
    q=allowed
    it=[q]
    while True:
        left=q&~roles(rows,pos,q)
        if left==q:
            return it
        q=left
        it.append(q)


def main():
    verify("执行前.json")
    verify("执行封存.json")
    g=read("../同组子项/回查核对.json")["items"]
    original=[[k,z["e"],z["v"]] for k,z in enumerate(g) if len(z["e"])>=3]
    assert original==read("inputs.json")
    got=read("执行/result.json")
    assert len(got)==5292
    summary={i:Counter() for i in ("free","given")}
    same=[]
    recurrence=[]
    cases=0
    full=[]
    sizes=Counter()
    private={}
    for k,e,v in original:
        for ids in permutations(range(len(v)),3):
            x=[e[z] for z in ids]
            y=[v[z] for z in ids]
            for b in (0,1):
                answers=flags(x,y,b)
                stat=summary[("free","given")[b]]
                sizes[f"{b}.{len(answers)}"]+=1
                passed=[]
                for q in range(16):
                    packet=covers(answers,q)
                    role=[roles(answers,w,q) for w in (1,2,4)]
                    assert all(bool(r)==any(s&p for s in packet) for r,p in zip(role,[1,2,4]))
                    passed.append([packet,*role])
                assert [k,list(ids),b,len(answers),passed]==got[cases], (k,ids,b)
                cases+=1
                stat["orders"]+=1
                stat["tables"]+=16
                for idx,bit in enumerate((1,2,4),start=1):
                    r=[a[idx] for a in passed]
                    for q in range(16):
                        larger=[u for u in range(16) if u&q==q]
                        assert all((r[u]&q)&~r[q]==0 for u in larger)
                    removal=eliminate(answers,bit,15)
                    absent=[u for u in range(16) if not r[u]]
                    biggest=removal[-1]
                    assert biggest in absent and all((u&biggest)==u for u in absent)
                    stat["address"]+=1
                    stat["chain"+str(len(removal)-1)]+=1
                    for q in range(16):
                        survive=q&~biggest!=0
                        assert survive==all(bool(r[u]) for u in range(16) if q&u==q)
                        if r[q]:
                            stat["active"]+=1
                            stat["robust"]+=int(survive)
                            stat["retains_original_role"]+=int(bool(r[15]&q))
                            stat["missed_by_ends"]+=int(bool(r[15]) and not survive)
                            stat["robust_without_old"]+=int(survive and not (r[15]&q))
                            if survive and not r[15]&q and "switch" not in private:
                                private["switch"]=[k,list(ids),b,idx,q,removal,passed]
                    if idx!=3:
                        continue
                    # C at q1, at q1+q2 and at q1+q2+q3.
                    pattern="".join(str(int(bool(r[u]))) for u in (1,3,7))
                    stat["C"+pattern]+=1
                    if pattern=="101":
                        assert r[1]==1 and r[3]==0 and r[7]==4
                        recurrence.append([k,list(ids),b])
                    if r[1] and not (r[9]&1) and r[9]&8:
                        stat["q4_takes_over"]+=1
                        same.append([k,list(ids),b])
                    if ids==(0,1,2) and g[k]["key"]==["2024-08",118,122,1]:
                        full.append({"base":b,"witness":answers,"answers":passed,"peel":removal})
    assert cases==len(got)
    print("checked",cases,"sizes",dict(sizes))
    for kind,stat in summary.items():
        print(kind,dict(stat))
    print("triples",len({(k,tuple(sorted(i))) for k,i,b in recurrence}),
          "source groups",len({k for k,i,b in recurrence}),"examples",recurrence[:5])
    assert len(full)==2
    return dict(summary=summary,sizes=sizes,reappears=recurrence,
                handoff=same,gem=full,other=private)


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    arg=p.add_mutually_exclusive_group()
    arg.add_argument("--check",type=Path)
    arg.add_argument("--out",type=Path)
    a=p.parse_args()
    out=json.loads(json.dumps(main(),allow_nan=False))
    if a.check:
        assert json.loads(a.check.read_bytes())==out
    if a.out:
        with a.out.open("x",encoding="utf8") as f:
            json.dump(out,f,ensure_ascii=False,indent=1)
