"""Stdlib-only cross-check of prefix results plus exploratory cached mappings.
Uses the original question order, original rankings, and existing length data only.
"""
import json,hashlib,math
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def load(p):return json.loads((ROOT/p).read_text(encoding='utf8'))
def varlen(i):return max(1,(i.bit_length()+6)//7)
def verify():
    z=load('readbatch_prefix.json')
    assert digest('readbatch_prefix.json')=='ebafc2eb563e48f07d54d27f1b895b8b60e4ac9528b224aacc2e35448a134a1e'
    assert z['script']==digest('readbatch_prefix.py') and z['lock']==digest('multiread_lock.json')
    assert z['original']==digest('multiread_trace.jsonl') and z['lengths']==digest('readbatch_prefix_lengths.jsonl')
    with (ROOT/'multiread_trace.jsonl').open(encoding='utf8') as x,(ROOT/'readbatch_prefix_lengths.jsonl').open(encoding='utf8') as side:
        allrows=[]
        for a,b in zip(x,side,strict=True):
            item=json.loads(a)
            costs=json.loads(b)
            assert costs['source']==item['source'] and len(costs['questions'])==item['queries']
            assert sum(costs['article'])==item['methods']['bm25']['arms']['eager']['work']['article_ids']
            allrows.append((item,costs))
    checks=0
    for group,ranking in z['data'].items():
        for method,kn in ranking.items():
            for k,records in kn.items():
                for width,expected in records.items():
                    c=Counter()
                    for doc,lengths in allrows:
                        total=doc['queries']
                        take=total if width=='all' else int(width)
                        if group=='matched8' and total<8:continue
                        if group=='complete_only' and total<take:continue
                        req=doc['methods'][method]['records'][:take]
                        selected=[set(q['rank'][:int(k)]) for q in req]
                        gold=[set(q['gold']) for q in req]
                        seen=set.union(*selected)
                        matched=[s&g for s,g in zip(selected,gold,strict=True)]
                        common=lengths['title']+sum(lengths['questions'][:take])
                        L=lengths['article']
                        def token_count(S):return sum(b for i,b in enumerate(L) if i in S)
                        c.update(docs=1,questions=len(req),positions=len(seen),selected_article_ids=token_count(seen),
                            all_article_ids=sum(L),all_positions=len(L),total_ids=token_count(seen)+common,full_ids=sum(L)+common,
                            hits=sum(map(len,matched)),asked=sum(map(len,gold)),matched_positions=len(set.union(*matched)),
                            marked_positions=len(set.union(*gold)),unused_selected_ids=token_count(seen-set.union(*matched)),
                            full_hits=sum(g==t for g,t in zip(gold,matched,strict=True)),
                            cached_full=sum(all(any(p in s for s in selected[:i+1]) for p in g) for i,g in enumerate(gold)),
                            returned=sum(map(len,selected)),no_new=sum(s<=set.union(*selected[:i]) for i,s in enumerate(selected) if i))
                    for key,val in c.items():assert val==expected['counts'][key],(group,method,k,width,key)
                    assert c['full_hits']<=c['cached_full']<=c['questions']
                    checks+=1
    print('prefix checks',checks)
    return allrows
def expansion(allrows):
    """No answer keys used to choose. Extra references incur actual protocol length."""
    rows=defaultdict(Counter)
    for doc,costs in allrows:
        records=doc['methods']['bm25']['records']
        old=doc['methods']['bm25']['arms']['lazy']
        sizes=old['packet_sizes']
        L=costs['article']
        def size(items):return sum(L[i] for i in items)
        def encoded(items):
            return varlen(len(items))+sum(varlen(i) for i in items)
        for w in (1,2,4,8,'all'):
            n=len(records) if w=='all' else min(w,len(records))
            for rule in ('base3','cap5','cap8','fill5','fill8','cache','unrestricted5','unrestricted8',
                         'matched5','matched8'):
                seen=set()
                tx=set()
                C=rows[w,rule]
                C.update(docs=1,base_wire=sum(sizes[:n]),common=costs['title']+sum(costs['questions'][:n]))
                for j,q in enumerate(records[:n]):
                    order=q['rank']
                    top=order[:3]
                    seen.update(top)
                    available=[i for i in order if i in seen]
                    if rule=='base3':keep=top
                    elif rule=='cache':keep=available
                    elif rule.startswith('cap'):keep=[i for i in order[:int(rule[-1])] if i in seen]
                    elif rule.startswith('fill'):keep=available[:int(rule[-1])]
                    elif rule.startswith('unrestricted'):keep=order[:int(rule[-1])]
                    elif rule.startswith('matched'):keep=order[:min(len(available),int(rule[-1]))]
                    else:raise ValueError()
                    assert set(top)<=set(keep)
                    if not rule.startswith(('unrestricted','matched')):assert set(keep)<=seen
                    # Deliberately read labels after choosing every position in the question.
                    gold=set(q['gold'])
                    tx.update(keep)
                    C.update(questions=1,selected=len(keep),article_ids_to_reader=size(keep),
                        supported=int(gold<=set(keep)),support_hits=len(gold.intersection(keep)),support_total=len(gold),
                        carried_additional=len(keep)-len(top),extra_map_bytes=encoded(keep)-encoded(top),
                        gained=int(gold<=set(keep) and not gold<=set(top)),precision_sum=len(gold&set(keep))/len(keep))
                C.update(encoded_ids=size(tx),encoded_fields=len(tx))
    out={}
    for (w,rule),v in rows.items():
        base=rows[w,'base3']
        extra_ids=v['article_ids_to_reader']-base['article_ids_to_reader']
        wire=None
        if not rule.startswith(('unrestricted','matched')):
            assert v['encoded_ids']==base['encoded_ids']
            wire=v['base_wire']+v['extra_map_bytes']
        assert v['supported']==base['supported']+v['gained']
        assert v['extra_map_bytes']==v['carried_additional']
        out.setdefault(w,{})[rule]=dict(counts=dict(v),joint=v['supported']/v['questions'],wire_bytes=wire,
           added_reader_ids=extra_ids,extra_reader_ids_per_gain=extra_ids/v['gained'] if v['gained'] else None,
           avg_precision=v['precision_sum']/v['questions'])
    for w,v in out.items():
        for k in ('5','8'):
            f=v['fill'+k]['counts'];r=v['matched'+k]['counts']
            assert f['selected']==r['selected']
            assert f['encoded_ids']<=r['encoded_ids']
    dest=ROOT/'readbatch_cached_mapping.json'
    result=dict(source=digest('readbatch_prefix.json'),script=digest(__file__),
        note='Post hoc. Prefix within a document uses only earlier and current top 3. capK intersects with global top K. fillK ranks visible positions and takes up to K. matchedK relaxes cache restriction and takes the same number of globally highest-ranked positions as fillK for that question. cache returns all available. The expanded output is different from measured arms. Additional LEB128 mapping bytes count exactly for existing cached positions; reader IDs count repeated source exposure only; do not infer latency. No new article IDs for cap/fill/cache.',
        data=out)
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print(digest(dest.name))
    for k,v in out['all'].items():
        c=v['counts']
        print(k,c['encoded_ids'],c['selected'],c['article_ids_to_reader'],c['support_hits'],c['supported'],c['gained'],v['wire_bytes'],v['extra_reader_ids_per_gain'])
if __name__=='__main__':expansion(verify())
