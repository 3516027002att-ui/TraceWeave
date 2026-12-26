"""Additional pre-opening receipts and independent check of exchangeable candidate columns."""
from itertools import combinations
from stage_scores import H, read, sealed, lock, digest, Path
from check_choices import np, reserve, MARK, save
from compare_columns import rank_and_assign, rank_vote

EXTRA = ["同文核验前", "同文距离前", "同文距离封存", "同文距离核对", "提议复算前", "同文前后比较",
         "合并异常", "距离分数失败", "距离复算前", "全体提议封存", "全体提议核对", "盲读齐备",
         "移位分数封存","移位分数核对","原位分数封存","原位分数核对","距离分数封存","距离分数核对"]


def run():
    packed=read(H/"qwenpack.json")
    diag=read(H/"同文前后比较.json")["t08"]
    for tag in EXTRA:
        if tag.endswith(("前","封存","异常","失败","齐备")):
            sealed(H/(tag+".json"))
    assert digest(H/"全体提议/predict.py")==digest(H/"提议合并实现/predict.py")
    for g,fn in [("同文距离","距离分数"),("提议复算","全体提议")]:
        io=read(H/(g+"输入.json"))
        orig=read(H/(fn+"输入.json"))
        assert set(io)==set(orig)
        changed=[i for i,h in io.items() if orig[i]!=h]
        assert changed==(["distance.py"] if g=="同文距离" else ["distance.npz"])
        assert io[changed[0]]==digest(H/"同文距离"/changed[0])
    rows={}
    with np.load(H/"全体提议/combined.npz")as z, np.load(H/"原位分数/scores.npz")as orig, np.load(H/"同文距离/distance.npz")as down:
        assert len(orig.files)==33*70
        for key in orig.files:
            assert z[key].tobytes()==orig[key].tobytes(),key
        for k,d in packed.items():
            duplicates=[[a,b] for a,b in combinations(range(len(d["f"])),2) if d["f"][a]==d["f"][b]]
            if not duplicates:continue
            assert k=="t08" and duplicates==[[6,8]]
            entries=[key for key in z.files if key.startswith(k+"_")]
            assert len(entries)==78
            report={}
            for key in entries:
                reserve()
                x=z[key]
                assert np.array_equal(x[:,6],x[:,8]),key
                r=rank_and_assign(x,d)
                affected={n:[i for i,a in enumerate(r["ranks"]) if (6 in a[:int(n)])!=(8 in a[:int(n)])]
                          for n in ("1","3")}
                pairs=[a[:3] for a in r["offers"] if {6,8}.intersection(a[3:])]
                report[key[4:]]=dict(top=affected, pair_has_either=pairs)
            for w in "uw":
                for l in ("0","12"):
                    pfx=k+"_"+w+"_"
                    sp=diag[pfx+l]
                    for typ,m in (("raw","qwen"),("fused","Tqwen")):
                        q=z[pfx+m+l]
                        assert rank_and_assign(q,d)==sp[typ]["after"]
                        v=down[pfx+l]
                        expected=v if typ=="raw" else orig[k+"_b_T"]+rank_vote(v)
                        assert np.array_equal(expected,q)
            rows[k]=report
    assert set(rows)=={"t08"}
    save("同文可变行",rows)
    lock(H/"同文修订齐备.json",[H/(n+".json")for n in EXTRA]+[H/"同文列与并列前.md",H/"同文可变行.json",Path(__file__)])
    print("same columns in all 78 methods. Original 2310 main matrices bit-identical.")


if __name__=="__main__":
    assert __debug__
    run()
