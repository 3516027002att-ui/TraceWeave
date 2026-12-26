"""Exact keys only. Count redundant computations per request, batch or unlimited cache."""
from __future__ import annotations
import hashlib,json,sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median,mean
from reusepool_extract import scan,checks,record,parts,docs,question,index
from reusepool_group import K,derive,SHUFFLES
from openhop_light import STOP

class Channel:
    """Only keep request incidence lists for keys observed more than once."""
    def __init__(self,*fields):
        self.fields=('n',*fields)
        self.total=[0]*len(self.fields)
        self.private=[0]*len(self.fields)
        self.seen={}
        self.duplicate=[]
    def add(self,key,q,*w):
        weight=(1,*w)
        assert len(weight)==len(self.total)
        for j,v in enumerate(weight):self.total[j]+=v
        i=self.seen.get(key)
        if i is None:
            self.seen[key]=q
            return
        if i>=0:
            self.seen[key]=-1-len(self.duplicate)
            self.duplicate.append(([i],weight))
            i=-len(self.duplicate)
        hits,known=self.duplicate[-1-i]
        assert known==weight and hits[-1]<=q
        if hits[-1]==q:
            for j,v in enumerate(weight):self.private[j]+=v
        else:
            hits.append(q)
    def output(self,plans):
        # Sum weights once for each request beyond its first group appearance.
        duplicate=[(qs,w) for qs,w in self.duplicate if len(qs)>1]
        def blocked(groups):
            eligible=set()
            save=[0]*len(self.fields)
            for qs,w in duplicate:
                seen=set()
                for q in qs:
                    bid=groups[q]
                    if bid in seen:
                        eligible.add(bid)
                    else:
                        seen.add(bid)
                repeats=len(qs)-len(seen)
                if repeats:
                    for j,v in enumerate(w):save[j]+=v*repeats
            return dict(zip(self.fields,save))|{'hit_groups':len(eligible)}
        out={name:blocked(plan) for name,plan in plans.items()}
        assert out['all']['n']==self.total[0]-self.private[0]-len(self.seen)
        for k in K:
            random_rows=[out.pop(f'random.{k}.{r}') for r in range(SHUFFLES)]
            for f in [*self.fields,'hit_groups']:
                vals=[v[f] for v in random_rows]
                out.setdefault('random.'+str(k),{})[f]=dict(avg=mean(vals),minimum=min(vals),maximum=max(vals),median=median(vals))
        return dict(raw=dict(zip(self.fields,self.total)),within=dict(zip(self.fields,self.private)),
                    distinct_keys=len(self.seen),cross_request_keys=len(duplicate),
                    max_questions=max([len(qs) for qs,w in duplicate]+[1]),cross=out)

def plan(schedules,n):
    def batch_map(batches):
        out=[-1]*n
        for b,seq in enumerate(batches):
            for q in seq:
                assert out[q]<0
                out[q]=b
        assert -1 not in out
        return out
    maps={'all':[0]*n}
    for typ,stores in schedules.items():
        for k,batches in stores.items():
            if typ=='random':
                for rep,perm in enumerate(batches):maps[f'random.{k}.{rep}']=batch_map(perm)
            else:maps[f'{typ}.{k}']=batch_map(batches)
    return maps

def structure(plans):
    pools=Channel('n_docs','n_sentences')
    documents=Channel('bytes','words','n_sentences')
    titles=Channel('bytes','words')
    sentences=Channel('bytes','words','distinct_words')
    checks_title=Channel('links')
    stable=Channel('n_links')
    ordered={}
    same_name=defaultdict(set)
    row_context={}
    changed=set()
    doc_context={}
    changed_docs=set()
    title_indices={}
    sent_indices={}
    for q,d in enumerate(scan()):
        g=d['context']
        forms,terms,loc,units,all_words,by,inc,out,links=index(g)
        heads=defaultdict(list)
        for idx,form in enumerate(forms):
            if form and (len(form)>1 or (form[0] not in STOP and len(form[0])>=2)):
                heads[form[0]].append(idx)
        pool=[]
        for i,t in enumerate(g['title']):
            title=title_indices.setdefault(t,len(title_indices))
            size=len(t.encode())
            titles.add(title,q,size,len(forms[i]))
            word_count=len(forms[i])
            ss=[]
            for j,text in enumerate(g['sentences'][i]):
                key=sent_indices.setdefault(text,len(sent_indices))
                ss.append(key)
                row=by[i][j]
                pieces,n=units[row]
                sentences.add(key,q,len(text.encode()),n,len(pieces))
                size+=len(text.encode())
                word_count+=n
                targets=tuple(sorted(forms[p] for p in links[row]))
                prev=row_context.setdefault(key,targets)
                if targets!=prev:changed.add(key)
                for w in sorted(pieces & heads.keys()):
                    for k in heads[w]:
                        if i!=k:checks_title.add((key,forms[k]),q,int(k in links[row]))
            dk=(title,tuple(ss))
            did=ordered.setdefault(dk,len(ordered))
            found=tuple(tuple(sorted(forms[k] for k in links[x])) for x in by[i])
            if doc_context.setdefault(did,found)!=found:changed_docs.add(did)
            same_name[title].add(did)
            pool.append(did)
            documents.add(did,q,size,word_count,len(ss))
        pools.add(tuple(pool),q,len(pool),len(loc))
        stable.add(tuple(sorted(pool)),q,sum(map(len,links)))
        assert len(pool)==len(set(pool))
        if q%400==0:checks()
    meta=dict(titles_with_multiple_documents=sum(len(v)>1 for v in same_name.values()),
              distinct_sentence_texts_with_changed_links=len(changed),
              repeated_docs_with_changed_links=len(changed_docs))
    del row_context,doc_context,ordered,title_indices,sent_indices,same_name
    print('index stage MiB',checks(),flush=True)
    return dict(pools=pools.output(plans),unordered_pools=stable.output(plans),documents=documents.output(plans),
                titles=titles.output(plans),sentences=sentences.output(plans),title_tests=checks_title.output(plans)),meta

def wire_data(path,plans,mode):
    assert mode in ('full','floor','selected')
    line=Channel('bytes','ids')
    title=Channel('bytes','ids')
    tail=Channel('bytes','ids')
    prefix=Channel('bytes','ids')
    unpositioned=Channel('bytes','ids')
    compact_doc=Channel('bytes','ids')
    head=Channel('bytes','ids')
    mismatch=Channel('bytes','ids')
    title_map={}
    sent_map={}
    with path.open(encoding='utf8') as saved:
        for q,d in enumerate(scan()):
            ident,h,dcost,counts,trace,selected=json.loads(next(saved))
            assert d['id']==ident
            g=d['context']
            marker=question(d['question'])
            head.add(marker,q,len(marker.encode()),h)
            use=None if mode=='full' else set(trace if mode=='floor' else selected)
            k=0
            for i,t in enumerate(g['title']):
                ti=title_map.setdefault(t,len(title_map))
                if mode=='full':
                    doc=docs(g,i)
                    compact_doc.add(doc,q,len(doc.encode()),dcost[i])
                for j,s in enumerate(g['sentences'][i]):
                    active=use is None or k in use
                    n,a,b,c,ok=counts[k]
                    k+=1
                    if not active:continue
                    si=sent_map.setdefault(s,len(sent_map))
                    text=record(g,i,j)
                    row_key=(i,j,ti,si)
                    line.add(row_key,q,len(text.encode()),n)
                    if ok:
                        first,second,last=parts(g,i,j)
                        assert n==a+b+c and first+second+last==text
                        prefix.add((i,j),q,len(first.encode()),a)
                        title.add(ti,q,len(second.encode()),b)
                        tail.add(si,q,len(last.encode()),c)
                        unpositioned.add((ti,si),q,len((second+last).encode()),b+c)
                    else:
                        mismatch.add(row_key,q,len(text.encode()),n)
            assert len(counts)==k
            if q%600==0:checks()
        assert not saved.read()
    del title_map,sent_map
    print(mode,'wire stage MiB',checks(),flush=True)
    result={name:channel.output(plans) for name,channel in [
        ('prefix',prefix),('title',title),('sentence',tail),('line',line),('without_position',unpositioned),
        ('fallback',mismatch),('question',head)]}
    if mode=='full':result['compact_doc']=compact_doc.output(plans)
    for m in ('bytes','ids'):
        assert result['line']['raw'][m]==sum(result[k]['raw'][m] for k in ('prefix','title','sentence','fallback'))
    return result

def measure(folder):
    initial=[d['question'] for d in scan(True)]
    schedules,ops,signature=derive(initial)
    plans=plan(schedules,len(initial))
    assert len(initial)==3692
    print('schedules locked',signature,checks(),flush=True)
    del schedules
    channels,meta=structure(plans)
    saved=folder/'reusepool_tokens.tmp'
    records={mode:wire_data(saved,plans,mode) for mode in ('full','floor','selected')}
    costs=json.loads((folder/'reusepool_tokens.json').read_bytes())
    reference=costs['counts']
    for mode,target in [('full','all'),('selected','picked'),('floor','floor')]:
        for m in ['bytes','ids']:
            expected=(reference[target+'_'+m] if mode!='floor' else costs['costs'][{'ids':'native_ids','bytes':'bytes_in'}[m]])
            assert expected==sum(records[mode][k]['raw'][m] for k in ('line','question'))
    with saved.open('rb') as f:
        token_digest=hashlib.file_digest(f,'sha256').hexdigest()
    with (folder/'reusepool_rank.tmp').open('rb') as f:
        rank_digest=hashlib.file_digest(f,'sha256').hexdigest()
    out=dict(schedules=signature,operations=ops,ranking_sha=rank_digest,token_sha=token_digest,
             structure=channels,diagnostics=meta,wire=records,peak_mib=checks())
    (folder/'reusepool_measure.json').write_text(json.dumps(out,indent=1),encoding='utf8')
    print('done',checks(),meta,flush=True)
if __name__=='__main__':
    assert __debug__
    measure(Path(sys.argv[1]))
