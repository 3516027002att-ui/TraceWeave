"""Check the complete set of original within-paragraph pairs and blind selection independently."""
import sys
from itertools import combinations
from collections import Counter,defaultdict
from pathlib import Path
from stage_scores import sealed,read,digest,lock,validate_provider,copy,H
from check_choices import np,save,reserve
from results import CORE

NAME="全文同源复算"


def collect(work):
    root=H/NAME
    sealed(H/(NAME+"前.json"))
    for path,h in read(H/(NAME+"输入.json")).items():
        assert digest(work/path)==h
    run=read(root/"run.json")
    validate_provider(run)
    assert run["exit"]==0 and run["spec_sha256"]==digest(H/(NAME+".txt"))
    for name in ("repeat.py","repeat.json"):copy(work/name,root/name)
    lock(H/(NAME+"交回.json"),[H/(NAME+"前.json")]+[f for f in root.iterdir() if f.is_file()])


def check():
    sealed(H/(NAME+"交回.json"))
    sealed(H/(NAME+"前.json"))
    output=read(H/NAME/"repeat.json")
    evidence=read(H/"原件逐处.json")
    V=read(H/"逐处复算.json")["articles"]
    doc=read(H/"answers.json")
    reader=read(H/"盲读位置.json")
    assert set(output)==set(evidence)==set(V)==set(doc)==set(reader) and len(doc)==33
    groups=defaultdict(Counter)
    bydoc={};witnesses=[]
    with np.load(H/"全体提议/combined.npz")as scores:
        for k,t in evidence.items():
            reserve()
            rows=doc[k]["slots"]
            ids=[e["id"]for e in t["objects"]]
            y=[ids.index(z)for p in t["paragraphs"]for z in p["targets"]]
            assert y==[r["j"]for r in rows]
            submitted=[t["choice"]for t in reader[k]]
            X={m:scores[k+"_"+m]for m in CORE}
            refs={m:{(r["i"],r["j"]):r for r in V[k]["methods"][m]["pairs"]}for m in CORE}
            c=bydoc[k]=Counter();index=0
            for g,p in enumerate(t["paragraphs"]):
                end=index+len(p["targets"])
                for i,j in combinations(range(index,end),2):
                    a,b=y[i],y[j]
                    eligible=rows[j]["at"]-rows[i]["at"]>=8 and not (rows[i]["risk"] or rows[j]["risk"])
                    right=(submitted[i],submitted[j])==(a,b)
                    item=[i,j,a==b,eligible,right]
                    group=("same" if a==b else "different")+("_eligible" if eligible else "_rest")
                    c[group]+=1
                    card=groups[group]
                    card["pairs"]+=1
                    card["reader_both"]+=int(right)
                    card["reader_same"]+=int(submitted[i]==submitted[j])
                    assert right==bool(V[k]["reader"][i] and V[k]["reader"][j])
                    for m,U in X.items():
                        diff=(float(U[i,a])-float(U[i,b]),float(U[j,b])-float(U[j,a]))
                        win=int(sum(diff)>1e-8)-int(sum(diff)<-1e-8)
                        own=sum(v>1e-8 for v in diff)
                        labels=[min(range(len(ids)),key=lambda j:(-U[row,j],j)) for row in (i,j)]
                        hits=sum(t==z for t,z in zip(labels,[a,b],strict=True))
                        same=labels[0]==labels[1]
                        item.append([win,own,hits,same])
                        assert ((i,j)in refs[m])==(a!=b and eligible)
                        if a!=b and eligible:
                            r=refs[m][i,j]
                            assert (win,hits==2,right)==(r["verdict"],r["both"],r["reader"])
                        if a==b:assert sum(diff)==0 and win==own==0
                        card[m+"_both"]+=int(hits==2)
                        card[m+"_same"]+=int(same)
                        card[f"{m}_win{win}_prefer{own}_top{hits}"]+=1
                    assert output[k][sum(c.values())-1]==item,(k,item)
                    if (k,i,j)in (("u02",0,1),("u07",1,2),("d12",25,26),("u18",3,4),("d04",7,8)):
                        witnesses.append([k,g,item,ids[a],ids[b]])
                index=end
            assert index==len(y) and len(output[k])==sum(c.values())
    for z,counts in groups.items():
        counts["docs"]=sum(c[z]>0 for c in bydoc.values())
        print(z,dict(counts))
    assert len(witnesses)==5 and groups["different_eligible"]["pairs"]==271
    assert sum(v["pairs"]for v in groups.values())==sum(len(a) for a in output.values())
    save("同段全部配对",dict(groups=dict(groups),articles=bydoc,witnesses=witnesses))


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="collect":collect(Path(sys.argv[2]))
    else:assert sys.argv[1:]==["--check"]
    check()
