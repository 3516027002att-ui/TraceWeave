"""Two intervention axes for one frozen four-class readout. No fitting on the test months."""
from check_tree import ROOT, OLD, V, np, read, verify, arg, Counter, cli, MODELS, inputs
from itertools import product

EPS = 1e-8


def sign(x):
    return 1 if x>EPS else -1 if x < -EPS else 0


def summarize(rows):
    out = {}
    for name, selected in [("all",rows),("in",[z for z in rows if z["truth"] is not None]),
            ("outside",[z for z in rows if z["truth"] is None]),
            ("unseen",[z for z in rows if z["truth"] is not None and z["new"]]),
            ("seen",[z for z in rows if z["truth"] is not None and not z["new"]]),
            ("early_equal",[z for z in rows if z["same_early"]]),
            ("early_diff",[z for z in rows if not z["same_early"]]),
            ("same_length",[z for z in rows if z["equal_tail"]]),
            ("test24",[z for z in rows if z["month"][:4]=="2024"]),
            ("test25",[z for z in rows if z["month"][:4]=="2025"])]:
        count=Counter(n=len(selected))
        for z in selected:
            for k,v in z["flags"].items():
                count[k]+=int(v)
        out[name]=dict(count)
    return out


def tails(a,b):
    # Same global indices, same parent-name token count, same remainder including the item.
    return a["tail"]==b["tail"] and a["pos"]==b["pos"] and a["ids"]==b["ids"] and a["tail"][-1]==0


def evaluate(k,h,units,ref,states,computed,old):
    labs=ref["labels"]
    items=[]
    names=labs+["Category"]
    for (m,j),u in units.items():
        i=u["indices"][0]
        child=u["child"][0]
        assert child and child==u["names"][0]
        y=labs.index(child) if child in labs else None
        z=dict(month=m,id=j,item=ref["names"][i],truth=y,new=i in u["new"],scope=u["scope"])
        where={(r,p):states[m,j,r,p] for r in V for p in names}
        sent=states[m,j,"I",""]
        def rec(a):
            return computed[a["batch"]]["scores"][str(h)][a["row"]]
        def get(r,name):
            return rec(states[m,j,r,name])
        def choose(a):
            return arg(np.array(a))
        diag=[get(r,p) for r,p in zip(V,u["names"])]
        g=[[rec(where[r,p]) for p in names] for r in V]
        v=[[choose(a) for a in line] for line in g]
        d=list(map(choose,diag))
        same={p:len({where[r,p]["prefix"] for r in V}) for p in names}
        assert len(set(same.values()))==1
        z["prefix_count"]=same[names[0]]
        z["same_early"]=z["prefix_count"]==1
        z["equal_tail"]=tails(where["B",labs[1]],where["B",labs[2]])
        z["iso_ok"]=all(sent["ids"]==t["ids"] for t in where.values())
        assert len({tuple(a["ids"]) for a in where.values()})==1
        z.update(diag=d,iso=choose(rec(sent)),winners=v,grid=g)
        f=z["flags"]={}
        pred=[p for r in v for p in r]
        gaps=[sorted(a)[-1]-sorted(a)[-2] for a in (sum(g,[])+[rec(sent)])]
        z["smallest_gap"]=min(gaps)
        f.update(iso_same=z["iso_ok"],ties=pred.count(None),near=sum(t<1e-4 for t in gaps))
        for l in (4,5):
            f["local"+str(l)]=any(len(set(line[:l]))>1 for line in v)
            f["earlier"+str(l)]=any(len({a[t] for a in v})>1 for t in range(l))
        if z["same_early"]:
            assert not f["earlier5"]
        f["fixed"]=len(set(pred))==1
        for a,r in enumerate(V):
            f["all_title_"+r]=v[a][:4]==list(range(4))
        f["all_title"]=all(f["all_title_"+r] for r in V)
        f["one_title"]=any(f["all_title_"+r] for r in V)
        z["capital_consumer_move"]=float((g[1][2][2]-g[1][2][1])-(g[1][1][2]-g[1][1][1]))
        f.update(moves=sign(z["capital_consumer_move"])>0,
            down=sign(z["capital_consumer_move"])<0, tinyMove=abs(z["capital_consumer_move"])<1e-4,
            switches=v[1][1]!=v[1][2], follows_pair=v[1][1:3]==[1,2],
            moves_keep=(z["capital_consumer_move"]>EPS and v[1][1]==v[1][2]))
        if y is not None:
            for a,r in enumerate(V):
                f[r]=d[a]==y
            f["iso"]=z["iso_ok"] and z["iso"]==y
            f["all15"]=all(t==y for t in pred)
            f["any15"]=y in pred
            for key in ["tri.max","word.mean",f"{k}.A.0.max",f"{k}.A.0.mean"]:
                f[key]=choose(old[key][i])==y
            w=(y+1)%4
            assert u["names"][2]==labs[w]
            def diff(a,t):
                return g[a][t][y]-g[a][t][w]
            one,two,three,four=diff(0,y),diff(0,w),diff(2,y),diff(2,w)
            dn0,dn1=two-one,four-three
            dr0,dr1=three-one,four-two
            assert abs(dn0+dr1-dr0-dn1)<1e-12 and d[0]==v[0][y] and d[2]==v[2][w]
            z["corners"]=[one,two,three,four]
            z["choices"]=[v[0][y],v[0][w],v[2][y],v[2][w]]
            z["delta"]=[dn0,dn1,dr0,dr1,four-one,dn1-dn0]
            z["near_changes"]=[a for a,t in enumerate(z["delta"]) if abs(t)<1e-4]
            f.update(same=d[0]==d[2],agree_three=len(set(d))==1,
                     near_opp=sign(dn0)*sign(dn1)<0,far_opp=sign(dr0)*sign(dr1)<0,
                     cancel0=sign(dn0)*sign(dr1)<0,cancel1=sign(dr0)*sign(dn1)<0,
                     same_off=d[0]==d[2] and len(set(z["choices"]))>1,
                     same_opp=d[0]==d[2] and (sign(dn0)*sign(dn1)<0 or sign(dr0)*sign(dr1)<0),
                     local_changes=d[0]!=v[0][w],earlier_changes=d[0]!=v[2][y],
                     hidden15=len(set(d))==1 and len(set(pred))>1,
                     joint_affected=d[0]!=d[2] and d[0]==v[0][w]==v[2][y],
                     signflip_local_big=sign(dn0)*sign(dn1)<0 and min(abs(dn0),abs(dn1))>1e-4)
        items.append(z)
    return dict(summary=summarize(items),rows=items)


def main():
    verify(ROOT/"读标题前.json")
    _,_,_,units,ref=inputs()
    selected=read(ROOT/"前缀核对.json")
    old=read(OLD/"类分数/similarities.json")["scores"]
    out={}
    for k in MODELS:
        states={(m,j,r,p):z for m,j,r,p,z in selected[k]["records"]}
        scores=read(ROOT/("算分一" if k in ("dec","qwen") else "算分二")/(k+".json"))["batches"]
        out[k]={}
        for h in scores["000"]["scores"]:
            item=out[k][h]=evaluate(k,int(h),units,ref,states,scores,old)
            if h=="0":
                assert item["summary"]["all"]["fixed"]==82
            if h in ("12","16"):
                print(k,item["summary"]["in"])
                print("same_length", {t:item["summary"]["same_length"].get(t) for t in ("n","moves","down","switches","follows_pair","moves_keep")})
    return out


if __name__=="__main__":
    cli(main)
