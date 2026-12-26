"""Independent, post-hoc coverage of submitted evidence, without trusting proposed row IDs."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys, json
from stage_scores import sealed, H, read, digest, lock, copy, validate_provider, exclusive

NAME="重查逐字定位"


def starts(s,x):
    assert x
    return [p for p in range(len(s)-len(x)+1) if s.startswith(x,p)]


def receipt(work):
    folder=H/NAME
    sealed(H/(NAME+"前.json"))
    run=read(folder/"run.json")
    validate_provider(run)
    assert run["exit"]==0 and run["spec_sha256"]==digest(H/(NAME+".txt"))
    for name,h in read(H/(NAME+"输入.json")).items():assert digest(work/name)==h
    assert read(work/"submissions.json")=={k:read(H/"逐处阅读"/k/"result.json")for k in read(H/"readers.json")}
    for f in ("spans.json","spans.py"):copy(work/f,folder/f)
    lock(H/(NAME+"交回.json"),[H/(NAME+"前.json")]+[p for p in folder.iterdir() if p.is_file()])


def check():
    sealed(H/(NAME+"交回.json"))
    sealed(H/"盲读齐备.json")
    data=read(H/"readers.json")
    truth=read(H/"answers.json")
    prior=read(H/"盲读位置.json")
    scans=read(H/NAME/"spans.json")
    assert set(data)==set(scans)==set(truth)==set(prior) and len(data)==33
    location=Counter()
    flagged=[]
    for k,d in data.items():
        choices=read(H/"逐处阅读"/k/"result.json")
        marks=[[(i,start)for i,start in enumerate(starts(p,"[REF]"))]for p in d["p"]]
        for r,(choice,old,item,y) in enumerate(zip(choices,prior[k],scans[k],truth[k]["slots"],strict=True)):
            q=choice["quote"];c=choice["caption"]
            by_q=[[p,i,t] for p,text in enumerate(d["p"])for i,z in marks[p]
                  for t in starts(text,q) if t<=z and z+5<=t+len(q)]
            by_c=[[j,t]for j,caption in enumerate(d["f"])for t in starts(caption,c)]
            assert item==dict(q=by_q,c=by_c),(k,r,by_q,by_c,item)
            spans={(p,i)for p,i,t in by_q};ids={j for j,t in by_c}
            p0,i0,f0=[choice[s]for s in ("p","i","f")]
            assert (p0,i0) in spans and f0 in ids
            assert old["unique"]==(sum(p==p0 for p,i in spans)==1)
            assert old["caption_unique"]==(sum(j==f0 for j,t in by_c)==1)
            good=f0==y["j"]
            local=old["unique"] and old["caption_unique"]
            singleton=len(spans)==len(ids)==1
            for group,test in (("all",True),("local",local),("single_mark",len(spans)==1),
                              ("single_caption",len(ids)==1),("single_pair",singleton),
                              ("local_only",local and not singleton),("many_equal",len(ids)>1 and len({d["f"][j]for j in ids})==1),
                              ("many_partial",len(ids)>1 and len({d["f"][j]for j in ids})>1),
                              ("single_position",len(by_q)==len(by_c)==1)):
                if test:
                    location[group]+=1
                    location[group+("_right" if good else "_wrong")]+=1
            if not singleton or not good:
                flagged.append(dict(doc=k,index=r,mark_options=len(spans),cap_options=sorted(ids),
                                    correct=y["j"],submitted=f0,local=local))
    assert location["all"]==637 and location["local"]==620 and location["all_right"]==600
    assert location["local_only"]==location["local"]-location["single_pair"]
    result=dict(counts=dict(location),exceptions=flagged)
    exclusive(H/"全篇逐字重查.json",(json.dumps(result,ensure_ascii=False,indent=1)+"\n").encode("utf8"))
    print(dict(location))


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="collect":receipt(Path(sys.argv[2]))
    else:assert sys.argv[1:]==["--check"]
    check()
