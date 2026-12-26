"""Recheck the extra controls specified in 标记移到段尾前 and the paired readings.
No new model calls. All outcomes are diagnostics, not additional independent tests.
"""
from collections import Counter,defaultdict
import sys
from check_choices import H, read, np, reserve, save, cent, cos, group
from stage_scores import sealed
from results import CORE,MOVE

def equal(a,b):return bool(np.array_equal(a,b))


def main():
    for n in ("核验前总封存","提议齐备","原位续接封存","移位续接封存","原位分数封存","移位分数封存"):
        sealed(H/(n+".json"))
    pack=read(H/"qwenpack.json")
    F,G=[H/(n+"续接")for n in ("原位","移位")]
    plans=[read(f/"qwen-pool.json") for f in (F,G)]
    assert plans[0]["starts"]==plans[1]["starts"]
    starts=plans[0]["starts"]
    idx=0
    D=read(H/"逐处复算.json")["articles"]
    c=Counter();docs={}
    changes=[]
    with np.load(F/"qwen-pool.npz")as a,np.load(G/"qwen-pool.npz")as b, \
         np.load(H/"原位分数/scores.npz") as z,np.load(H/"移位分数/scores.npz")as move:
        full,tail=a["m12"],b["m12"]
        for k,d in pack.items():
            reserve()
            u=starts[idx];end=starts[idx+len(d["p"])]
            until=starts[idx+len(d["p"])+len(d["f"])]
            table=[full[end:until],tail[end:until]]
            assert equal(*table)
            col=cent(group(table[0],d["f"]))
            raw=[v[u+1:end:4]for v in (full,tail)]
            rows={};one=[]
            offset=0
            for g,p in enumerate(d["p"]):
                n=p.count("[REF]")
                for i in range(n):
                    if i==0:
                        row=offset+i
                        assert equal(raw[0][row],raw[1][row])
                        c["left_first_same"]+=1
                        if n==1:one.append(row)
                offset+=n
            assert offset*4==end-u
            idx+=len(d["p"])+len(d["f"])
            empty=np.array([t=="missing" for t in read(H/"local33.json")[k]["p"][1::4]])
            assert len(empty)==offset
            lhs=[]
            for src,pool in zip((z,move),raw,strict=True):
                v=pool.copy()
                v[empty]=0;v[~empty]=cent(pool[~empty])
                y=cos(v,col)
                assert np.abs(y-src[k+"_l_qwen12"]).max()<1e-10
                lhs.append(src[k+"_l_qwen12"])
            # Keep the original article centre fixed and re-score the moved vectors.
            old=raw[0][~empty].mean(0)
            counter=[x-old for x in raw]
            for u0 in counter:u0[empty]=0
            fixed=[cos(t,col)for t in counter]
            assert equal(fixed[0][one],fixed[1][one])
            c["one"]+=len(one)
            for row in one:
                c["one_empty"]+=int(empty[row])
                c["left_changed"]+=int(np.max(abs(lhs[0][row]-lhs[1][row]))>1e-8)
                c["left_top_changed"]+=int(lhs[0][row].argmax()!=lhs[1][row].argmax())
            m=k+"_b_Tqwen12"
            orig=np.argmax(z[m],axis=1);alt=np.argmax(move[m],axis=1)
            U=D[k]["methods"][CORE[-1]]
            V=D[k]["methods"][MOVE]
            n=Counter()
            for i,(x,y) in enumerate(zip(U["ranks"],V["ranks"],strict=True)):
                n["picked_different"]+=int(orig[i]!=alt[i])
                n["lost_top"]+=int(x==1 and y!=1)
                n["gained_top"]+=int(x!=1 and y==1)
                n["lost_three"]+=int(x<=3 and y>3)
                n["gained_three"]+=int(x>3 and y<=3)
            for p,q in zip(U["pairs"],V["pairs"],strict=True):
                assert (p["p"],p["i"],p["j"],p["a"],p["b"])==(q["p"],q["i"],q["j"],q["a"],q["b"])
                n["order_flips"]+=int(p["verdict"]!=q["verdict"])
                n["gained_order"]+=int(p["verdict"]<q["verdict"])
                n["lost_order"]+=int(p["verdict"]>q["verdict"])
                n["both_flips"]+=int(p["both"]!=q["both"])
                if p["verdict"]!=q["verdict"] or p["both"]!=q["both"]:
                    changes.append([k,p["p"],p["i"],p["j"],p["margin"],q["margin"],p["both"],q["both"]])
            c.update(n);docs[k]=dict(n)
    assert idx==793 and c["left_first_same"]==408
    print(dict(c))
    save("移位差异",dict(summary=dict(c),changes=changes,docs=docs))


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--after-seal"]
    main()
