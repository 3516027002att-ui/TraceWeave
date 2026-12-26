"""Descriptive work and evidence tradeoffs for prefixes of frozen MultiRC.
Read existing local cache only. No benchmark, no model inference, no network.
"""
import multiread_main as m
from multiread_verify import parse
import readbatch_audit as audit
import json,sys
from collections import Counter,defaultdict
import math
from pathlib import Path
d=m.data
ROOT=d.ROOT
PATH=ROOT/'readbatch_prefix.json'
CACHE=ROOT/'readbatch_prefix_lengths.jsonl'
WIDTHS=(1,2,4,8,'all')
METHODS=('bm25','jaccard','ridge')
COHORTS=('capped83','matched8','complete_only')
def local():
    audit.audit()
    assert (d.CACHE/'dev.json').is_file()
    raw=(d.CACHE/'dev.json').read_bytes()
    assert d.sha(raw)==json.loads(m.OUT.read_text(encoding='utf8'))['dev_sha']
    assert d.digest(m.TOKEN)==json.loads(m.LOCK.read_text(encoding='utf8'))['protocol']['tokenizer']
    print('guard',m.gate())
    m.P.nice(m.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    tk=m.tokenizers.Tokenizer.from_file(str(m.TOKEN))
    def cost(s):return len(tk.encode(s,add_special_tokens=False).ids)
    with m.TRACE.open(encoding='utf8') as trace, CACHE.open('w',encoding='utf8',newline='\n') as out:
        for doc,line in zip(json.loads(raw)['data'],trace,strict=True):
            z=json.loads(line)
            para=doc['paragraph']
            assert z['source']==d.sha(para['text'].encode('utf8'))
            assert doc['id']==z['id']
            c=[cost(s) for _,_,s in parse(para['text'])]
            title=cost(doc['id'])
            q=[]
            for req,rec in zip(para['questions'],z['methods']['bm25']['records'],strict=True):
                assert str(req['idx'])==rec['key'] and sorted(req['sentences_used'])==rec['gold']
                q.append(cost(req['question'])+sum(cost(a['text']) for a in req['answers']))
            target=z['methods']['bm25']['arms']['full']['work']
            assert sum(c)==target['article_ids'] and title==target['title_ids'] and sum(q)==target['query_ids']
            assert len(c)==z['sentences'] and len(q)==z['queries']
            for method in METHODS:
                a=z['methods'][method]
                sel={i for r in a['records'] for i in r['rank'][:3]}
                assert sum(c[i] for i in sel)==a['arms']['lazy']['work']['article_ids']
            out.write(json.dumps(dict(source=z['source'],article=c,questions=q,title=title),separators=(',',':'))+'\n')
    print('lengths',m.memory(),d.digest(CACHE))
def estimate(z,fields,method,n,k):
    rows=z['methods'][method]['records'][:n]
    costs=fields['article']
    common=fields['title']+sum(fields['questions'][:n])
    def ids(pos):return sum(costs[i] for i in pos)
    seen=set()
    gold=set()
    matched=set()
    other=Counter()
    for j,x in enumerate(rows):
        keep=set(x['rank'][:k])
        wanted=set(x['gold'])
        hits=keep&wanted
        # Positions are matched only on the question where they are requested.
        seen.update(keep)
        gold.update(wanted)
        matched.update(hits)
        other.update(returned=len(keep),asked=len(wanted),hits=len(hits),full_hits=int(wanted<=keep),
            any_hit=int(bool(hits)),recall_sum=len(hits)/len(wanted),no_new=int(j>0 and not keep.difference(previous)),
            cached_full=int(wanted<=seen),cached_hits=len(wanted&seen),repeated_ids=ids(keep))
        previous=seen.copy()
    out=Counter(docs=1,questions=n,all_positions=len(costs),all_article_ids=sum(costs),positions=len(seen),
        selected_article_ids=ids(seen),shared_ids=common,total_ids=ids(seen)+common,full_ids=sum(costs)+common,
        marked_positions=len(gold),marked_ids=ids(gold),matched_positions=len(matched),matched_ids=ids(matched),
        unused_selected_ids=ids(seen-matched),potential_recovery_ids=ids(gold-seen),
        marked_in_cache=len(gold&seen),all_selected=int(len(seen)==len(costs)))
    out.update(other)
    return out
def ratios(a):
    def ratio(x,y):
        if not a[y]:return None
        return a[x]/a[y]
    return dict(counts=dict(a),position_ratio=ratio('positions','all_positions'),
        article_ratio=ratio('selected_article_ids','all_article_ids'),all_id_ratio=ratio('total_ids','full_ids'),
        recall=ratio('recall_sum','questions'),pooled_recall=ratio('hits','asked'),joint=ratio('full_hits','questions'),
        precision=ratio('hits','returned'),cost_per_hit=ratio('selected_article_ids','hits'),
        cost_per_matched_position=ratio('selected_article_ids','matched_positions'),
        cost_per_joint=ratio('selected_article_ids','full_hits'),all_fields_per_joint=ratio('total_ids','full_hits'),
        full_article_per_joint=ratio('all_article_ids','full_hits'),full_per_joint=ratio('full_ids','full_hits'),
        availability=ratio('cached_full','questions'),distinct_hit_share=ratio('matched_positions','marked_positions'))
def compute():
    allrows=defaultdict(Counter)
    obs=Counter()
    with m.TRACE.open(encoding='utf8') as src,CACHE.open(encoding='utf8') as side:
        for line,lengths in zip(src,side,strict=True):
            z,fields=json.loads(line),json.loads(lengths)
            assert z['source']==fields['source']
            n=z['queries']
            obs[n]+=1
            for width in WIDTHS:
                used=n if width=='all' else min(n,width)
                groups=['capped83']
                if n>=8:groups.append('matched8')
                if width=='all' or n>=width:groups.append('complete_only')
                for method in METHODS:
                    for k in (3,5,8):
                        s=estimate(z,fields,method,used,k)
                        for cohort in groups:allrows[cohort,method,k,width].update(s)
    data={}
    for group in COHORTS:
        data[group]={}
        for method in METHODS:
            data[group][method]={}
            for k in (3,5,8):
                data[group][method][k]={}
                for w in WIDTHS:
                    data[group][method][k][w]=ratios(allrows[group,method,k,w])
    details=dict(original=d.digest(m.TRACE),lengths=d.digest(CACHE),lock=d.digest(m.LOCK),
        script=d.digest(__file__),source='Post hoc accounting only. Prefix = first min(n,width) questions in original order. Distinct physical positions per source. A matched position must have at least one question where both selected and annotated. Cached availability includes prior selections at time of request and does not constitute a delivered hit. k=3 is the frozen primary. k=5 and 8 use saved complete ranking only. No timing or concurrency claims.',
        histogram=obs,data=data)
    m.dump(PATH,details)
    for group in COHORTS:
        for w,v in data[group]['bm25'][3].items():
            a=v['counts']
            print(group,w,*[a[t] for t in ('docs','questions','positions','all_positions','selected_article_ids','all_article_ids','total_ids','full_ids','hits','asked','full_hits','cached_full','matched_positions')],round(v['cost_per_hit'],1),round(v['cost_per_joint'],1))
    print('done',d.digest(PATH))
if __name__=='__main__':
    if sys.argv[1]=='lengths':local()
    elif sys.argv[1]=='aggregate':
        m.gate(light=True)
        compute()
    else:raise ValueError()
