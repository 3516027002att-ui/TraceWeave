"""No downloads, no writes, no tokenizer needed. Check all 135 and 50 scenarios."""
import readbatch_prefix_check as p
from collections import Counter
def run():
    assert __debug__
    data=p.verify()
    z=p.load('readbatch_cached_mapping.json')
    assert z['source']==p.digest('readbatch_prefix.json')
    assert z['script']==p.digest('readbatch_prefix_check.py')
    assert p.digest('readbatch_cached_mapping.json')=='981ea6d2803ead9c48523edb496f3d80e709905bd53ca871a1c08c3053aba890'
    keys=0
    for w,variants in z['data'].items():
        counts={key:Counter() for key in variants}
        for doc,lengths in data:
            rec=doc['methods']['bm25']['records']
            n=doc['queries'] if w=='all' else min(int(w),doc['queries'])
            ranked=[q['rank'] for q in rec[:n]]
            meter={name:set() for name in variants}
            for j,order in enumerate(ranked):
                # Reconstruct availability directly from all accessible past prefixes.
                seen=set(i for row in ranked[:j+1] for i in row[:3])
                chosen={'base3':order[:3],'cache':list(seen)}
                for cap in [5,8]:
                    i=str(cap)
                    chosen['cap'+i]=list(seen.intersection(order[:cap]))
                    chosen['fill'+i]=sorted(seen,key=order.index)[:cap]
                    chosen['matched'+i]=order[:min(cap,len(seen))]
                    chosen['unrestricted'+i]=order[:cap]
                evidence=set(rec[j]['gold'])
                for key,pick in chosen.items():
                    meter[key].update(pick)
                    assert len(pick)<128 and all(i<128 for i in pick)
                    counts[key].update(questions=1,selected=len(pick),article_ids_to_reader=sum(lengths['article'][x] for x in pick),
                        supported=int(evidence<=set(pick)),support_hits=len(evidence.intersection(pick)),support_total=len(evidence),
                        extra_map_bytes=len(pick)-3,base_wire=doc['methods']['bm25']['arms']['lazy']['packet_sizes'][j])
            for key,pos in meter.items():
                counts[key].update(encoded_fields=len(pos),encoded_ids=sum(lengths['article'][i] for i in pos))
        for key,c in counts.items():
            for k,v in c.items():assert variants[key]['counts'][k]==v
            wire=variants[key]['wire_bytes']
            if wire is not None:assert wire==c['base_wire']+c['extra_map_bytes']
            assert variants[key]['added_reader_ids']==c['article_ids_to_reader']-counts['base3']['article_ids_to_reader']
            keys+=1
    print('PASS',keys,'cached mapping scenarios')
if __name__=='__main__':run()
