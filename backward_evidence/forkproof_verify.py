"""Check stored results, replay the concrete pollution example and source API."""
from collections import Counter
from statistics import median
from hashlib import sha256
import json
import forkproof_logic as fp
import forkproof_main as m
import forkproof_extra as e
import forkproof_cases as c

def read(key):return json.loads((m.BASE/("forkproof_"+key+".json")).read_text(encoding="utf8"))
def check():
    m.verify()
    p=read("results")
    y=read("extra_results")
    assert p["hash"]==sha256(m.LOCK.read_bytes()).hexdigest()
    assert y["hash"]==sha256(e.LOCK.read_bytes()).hexdigest()
    before=read("extra_lock")
    now=e.config()
    h=before["hashes"].pop("forkproof_results.json")
    h2=now["hashes"].pop("forkproof_results.json")
    assert now==before
    print("Primary timings retain original hash",h==h2)
    direct=p["direct"]
    assert (direct["nodes"],direct["source_queries"],direct["world_prefixes"],direct["foreign_rejected"])==(792,23866,18749,848)
    assert len(p["synthetic"])==20 and len(y["data"])==12
    assert len(y["real"])==len(p["real"])==24
    seen=sum((Counter(z["checked"]) for z in p["real"]),Counter())
    assert (seen["nodes"],seen["versions"],seen["current_wrong_versions"],seen["same_status_wrong_cuts"])==(360,336,260,1104)
    for z in p["synthetic"]+p["real"]:
        cm,rm=z['work']['copy'],z['work']['rollback']
        assert cm['attempt']==rm['attempt']
        assert cm['events']==rm['events']==z['checked']['local_events']
    for z in y['data']+y['real']:
        p1=z['stats']['copy']
        p2=z['stats']['rollback']
        assert p1['attempt']==p2['attempt']
        assert p1['events']==p2['events']==z['output']['events']
    compact=next(z for z in y["data"] if z["w"]==8192)
    assert compact["m"]==8202
    assert tuple(compact["stats"][alg]["attempt"] for alg in ("leaf","copy","rollback"))==(262624,8378,8378)
    for kind in ("resource","extra_resource"):assert read(kind)["exit"]==0
    assert len(p['fresh'])==9 and len(y['fresh'])==6
    assert max(z["end"]["peak"] for z in p["fresh"]+y["fresh"])<150*2**20
    tree=c.example()
    good=fp.build(tree,"rollback")
    bad=fp.build(tree,"unsafe")
    assert good==fp.build(tree,"copy",reverse=True)==fp.build(tree,"independent")
    a=(0,0)
    assert fp.lookup(tree,good,2,1,(a,))==(2,(2,4),(2,4))
    assert fp.lookup(tree,bad,2,1,(a,))==(2,(2,5),(2,5))
    assert fp.lookup(tree,good,2,1,(a,(0,1)))==(2,(2,4),None)
    assert fp.lookup(tree,good,2,1,(a,(2,1)))==(2,(4,5),(4,5))
    try:fp.lookup(tree,good,2,1,((1,0),))
    except KeyError:pass
    else:raise AssertionError("sibling must be rejected")
    output=fp.timeline(tree,good,1,2)
    assert output[2][((0,0),(2,1))]==(4,5)
    print("Right branch history",output)
    print("Right branch deleting A",fp.lookup(tree,good,2,1,(a,)))
    print("Right branch deleting A and first rule",fp.lookup(tree,good,2,1,(a,(0,1))))
    print("Right branch deleting A and direct fact",fp.lookup(tree,good,2,1,(a,(2,1))))
    print("All checks passed.")

if __name__=="__main__":check()
