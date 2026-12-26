"""Historical intra-law article retrieval on Chinese government texts, no models.

Run python -B natural_ref.py. The shipped natural_ref_sources.json supplies a frozen
manifest. To build a manifest from a local source_manifest.json mapping Chinese
titles to [official_url, cache_filename], use --freeze on a fresh checkout only.
Raw HTML is kept in TEMP, not in the repository. No remote code is executed.
"""
import argparse
import collections
import hashlib
import html
import json
import math
import platform
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BASE=Path(__file__).resolve().parent
CACHE=Path(tempfile.gettempdir())/'openo1-ref-audit-181214-3229'
MANIFEST=BASE/'natural_ref_sources.json'
KS=(1,4,8,16,32)
TIMES=('at_reference','sentence_end')
RARE=8
NUM='[零〇一二三四五六七八九十百千两0-9]+'
HEAD=re.compile(r'^(第'+NUM+r'条(?:之'+NUM+r')?)\s*(.*)')
REF=re.compile(r'本法(第'+NUM+r'条(?:之'+NUM+r')?)')
MASK=re.compile(r'(?:本法)?第'+NUM+r'[条款项目章节编](?:之'+NUM+r')?|[（(]'+NUM+r'[）)]')
COMMON=set('本法 规定 依照 按照 根据 适用 前款 下列 条规 的规 本条'.split())
PLAN={
 'unit':'Article, within one official text. Index each completed article once. The current article never enters its own candidate set. No cross-document features or future document frequencies.',
 'reference':'Every literal occurrence matching '+REF.pattern+'. Only explicit backward pointers are scored. No expansion of lists, ranges, implicit references or external laws. A multi-pointer context contributes one row per explicit match.',
 'source_policy':'SPP legal directories index.shtml and index_2.shtml, URLs through 2025-12, title starting 中华人民共和国 and ending 法, plus 刑法（1997年修订）. First title occurrence. Added Civil Code via SPC and Company Law via State Council. Static published texts, not necessarily current law.',
 'times':{'at_reference':'Current article prefix up to and including masked citation.',
          'sentence_end':'Same prefix extended to first 。！？ or paragraph end after this occurrence. No later text in the query.'},
 'mask':'Candidate and query headers absent. Replace all numbered article, clause, item, division references and enumerators by a boundary. Never form bigrams across the resulting gaps. Gold pointer used only to filter and score, and for the separate unmasked control.',
 'ranking':'Distinct query Chinese character bigrams excluding fixed stop list. BM25 k1=1.2 b=0.75 idf=ln(1+(N-df+0.5)/(df+0.5)). Equal scores favor recency. Full scan scores every prior article. Exact postings score all positive candidates and fill any unused slots by recency, checked against exhaustive top-k. Rare8 uses union of the eight least frequent positive query postings (term ties lexical), reranks with all query terms, no filler.',
 'stop_bigrams':sorted(COMMON),
 'budgets':KS, 'rare_terms':RARE,
 'costs':'Lengths count Unicode characters in whitespace-normalized article bodies, punctuation and original embedded references included. Article headers and metadata excluded. Last sentences count text actually selected. For the last-sentence baseline report any touched target and entire target separately. Scored characters denote size of reranked candidate bodies, not physical bytes read. Includes duplicate costs across queries. Index size is separate.',
 'limits':'Reference target means the explicitly addressed article. Neither logical completeness nor legal interpretation is measured. A masked query can have several correct targets. No deduplication of repeated formulae or repeated questions.',
}
def sha(data):
    return hashlib.sha256(data).hexdigest()

def dump(path, d):
    path.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n',encoding='utf8')

def cn(num):
    result=0
    last=0
    for c in num:
        if c in '十百千':
            result+=(last or 1)*{'十':10,'百':100,'千':1000}[c]
            last=0
        elif c in '零〇':
            last=0
        else:
            last='零一二三四五六七八九'.index(c)
    return result+last

def parse(raw):
    x=raw.decode('utf8')
    x=re.sub(r'<!--.*?-->|<(script|style)\b[^>]*>.*?</\1\s*>','',x,flags=re.I|re.S)
    x=re.sub(r'</(?:div|p|li)>|<br[^>]*>', '\n', x,flags=re.I)
    x=html.unescape(re.sub(r'<[^>]+>','',x))
    entries={}
    expected=1
    label=None
    for line in x.splitlines():
        s=re.sub(r'\s+','',line)
        if not s:
            continue
        if label and s.startswith(('[责任编辑','责任编辑：','【我要纠错】','附件一：')):
            break
        if (m:=HEAD.match(s)):
            label,body=m.groups()
            assert label not in entries, label
            n=cn(label[1:].split('条')[0])
            if '条之' in label:
                assert n==expected-1
            else:
                assert n==expected, (label,expected)
                expected+=1
            entries[label]=[body]
        elif label and not re.match(r'^第'+NUM+r'[章节编分]',s) and not re.match(r'^第'+NUM+r'分编',s):
            entries[label].append(s)
    assert expected>10
    assert '施行' in ''.join(entries[label]), label
    return {k:'\n'.join(v) for k,v in entries.items()}

def body_hash(d):
    return sha('\n'.join(k+'\t'+s for k,s in d.items()).encode())

def getraw(url,fn):
    assert re.fullmatch(r'https://www\.(?:spp|court)\.gov\.cn/[^?#]+|https://www\.gov\.cn/[^?#]+',url)
    assert fn==Path(fn).name
    CACHE.mkdir(parents=True,exist_ok=True)
    p=CACHE/fn
    if not p.exists():
        with urllib.request.urlopen(url,timeout=25) as src:
            data=src.read(2000001)
        assert 1000<len(data)<=2000000
        p.write_bytes(data)
        time.sleep(0.45)
    return p.read_bytes()

def freeze(spec):
    assert not MANIFEST.exists(), 'Do not silently overwrite the frozen source manifest.'
    meta=[]
    for title,(url,fn) in json.loads(Path(spec).read_text(encoding='utf8')).items():
        raw=getraw(url,fn)
        d=parse(raw)
        meta.append(dict(title=title,url=url,cache_name=fn,html_sha256=sha(raw),text_sha256=body_hash(d),
                         articles=len(d),chars=sum(len(s.replace('\n','')) for s in d.values())))
    out={'plan':PLAN,'script_sha256':sha(Path(__file__).read_bytes()),'sources':meta}
    dump(MANIFEST,out)
    print('frozen',len(meta),sum(r['articles'] for r in meta),sum(r['chars'] for r in meta),out['script_sha256'])

def mask(text):
    return MASK.sub(' ',text)

def terms(text):
    c=collections.Counter()
    for run in re.findall(r'[\u4e00-\u9fff]+',text):
        c.update(run[i:i+2] for i in range(len(run)-1) if run[i:i+2] not in COMMON)
    return c

def sentences(text):
    return [s for s in re.findall(r'[^。！？\n]+[。！？]?|[。！？]',text) if s]

class Index:
    def __init__(self):
        self.labels={}
        self.body=[]
        self.size=[]
        self.sent=[]
        self.segments=[]
        self.post=collections.defaultdict(list)
        self.tf=[]
        self.dl=[]
        self.total=0
        self.chars=0

    def put(self,label,text):
        i=len(self.tf)
        self.labels[label]=i
        parts=sentences(text)
        self.sent.extend((i,len(s)) for s in parts)
        size=len(text.replace('\n',''))
        assert size==sum(map(len,parts))
        self.size.append(size)
        self.chars+=size
        self.body.append(text)
        self.segments.append(len(parts))
        f=terms(mask(text))
        self.tf.append(f)
        n=sum(f.values())
        self.dl.append(n)
        self.total+=n
        for k in f:
            self.post[k].append(i)

    def rank(self,masked):
        """Receives only a masked prefix, never a reference label or gold index."""
        N=len(self.tf)
        avg=self.total/N or 1
        q=sorted((x for x in terms(masked) if x in self.post),key=lambda x:(len(self.post[x]),x))
        idf={x:math.log1p((N-len(self.post[x])+.5)/(len(self.post[x])+.5)) for x in q}
        def score(i):
            f=self.tf[i]
            norm=1.2*(.25+.75*self.dl[i]/avg)
            return sum(idf[x]*f[x]*2.2/(f[x]+norm) for x in q if x in f)
        def order(d):
            return sorted(d,key=lambda i:(d[i],i),reverse=True)
        exhaustive={i:score(i) for i in range(N)}
        full=order(exhaustive)
        positive=set()
        thin=set()
        for j,x in enumerate(q):
            positive.update(self.post[x])
            if j<RARE:
                thin.update(self.post[x])
        exact=order({i:score(i) for i in positive})
        if len(exact)<max(KS):
            exact.extend(i for i in reversed(range(N)) if i not in positive)
        assert full[:max(KS)]==exact[:max(KS)]
        sparse=order({i:score(i) for i in thin})
        costs={}
        for key,ids,qs in [('bm25_scan',range(N),()),('inverted_exact',positive,q),('rare8',thin,q[:RARE])]:
            costs[key]=[len(ids),sum(self.size[i] for i in ids),sum(len(self.post[x]) for x in qs)]
        return dict(bm25_scan=full[:max(KS)],inverted_exact=exact[:max(KS)],rare8=sparse,
                    recent_articles=list(range(N-1,max(-1,N-1-max(KS)),-1))), costs, exhaustive, len(q)


def summarize(rows,timepoint):
    n=len(rows)
    if not n:
        return {'queries':0}
    vec=[r[timepoint] for r in rows]
    counts={'queries':n,'documents':len({r['doc'] for r in rows}),
            'source_articles':len({(r['doc'],r['src']) for r in rows}),
            'zero_overlapping_terms':sum(v['terms_seen']==0 for v in vec),
            'zero_target_score':sum(v['target_zero'] for v in vec),
            'sparse_pool_hits':sum(v['rare_pool'] for v in vec),
            'history_articles':sum(r['history'] for r in rows),'history_chars':sum(r['history_chars'] for r in rows),
            'history_sentences':sum(r['sentences'] for r in rows),
            'query_chars':sum(v['chars'] for v in vec),
            'cost':{},'methods':{}}
    for key in vec[0]['cost']:
        count,chars,post=[sum(v['cost'][key][j] for v in vec) for j in range(3)]
        counts['cost'][key]={'scored_articles':count,'scored_chars':chars,'postings_traversed':post,
             'article_fraction':count/counts['history_articles'],'char_fraction':chars/counts['history_chars']}
    for key in vec[0]['methods']:
        stats=[]
        for j,k in enumerate(KS):
            a=[v['methods'][key][j] for v in vec]
            hit,read,num,full=[sum(z[w] for z in a) for w in range(4)]
            docs=collections.defaultdict(list)
            for r,z in zip(rows,a):
                docs[r['doc']].append(z[0])
            stats.append({'k':k,'hits':hit,'recall':hit/n,'document_macro':sum(sum(b)/len(b) for b in docs.values())/len(docs),
                         'whole_target_recall':full/n,'selected_chars':read,'chars_per_query':read/n,
                         'units_per_query':num/n,'char_fraction':read/counts['history_chars']})
        counts['methods'][key]=stats
    return counts

def benchmark(index,masked,target):
    ranked,cost,all_scores,n=index.rank(masked)
    result={'chars':len(masked.replace(' ','').replace('\n','')),'terms_seen':n,'target_zero':not all_scores[target],
            'rare_pool':target in ranked['rare8'],'cost':cost,'methods':{}}
    for key,order in ranked.items():
        a=[]
        for k in KS:
            selected=order[:k]
            hit=int(target in selected)
            a.append((hit,sum(index.size[i] for i in selected),len(selected),hit))
        result['methods'][key]=a
    result['methods']['recent_sentences']=[]
    for k in KS:
        chosen=index.sent[-k:]
        got=sum(i==target for i,_ in chosen)
        result['methods']['recent_sentences'].append((int(got>0),sum(c for i,c in chosen),len(chosen),int(got==index.segments[target])))
    return result

def measure(src,doc,d):
    ix=Index()
    counts=collections.Counter()
    rows=[]
    for label,text in d.items():
        for match in REF.finditer(text):
            counts['explicit']+=1
            cited=match[1]
            if cited not in ix.labels:
                reason='same' if label==cited else 'not_earlier_or_not_found'
                counts[reason]+=1
                continue
            target=ix.labels[cited]
            start=match.end()
            boundary=re.search('[。！？\n]',text[start:])
            end=start+boundary.end() if boundary else len(text)
            row={'doc':doc,'src':label,'offset':match.start(),'literal':match[0],'gold':cited,
                 'history':len(ix.tf),'history_chars':ix.chars,'sentences':len(ix.sent),
                 'distance':len(ix.tf)-target}
            for timepoint,cut in zip(TIMES,(start,end)):
                msg=mask(text[:cut])
                assert not REF.search(msg) and not MASK.search(msg)
                result=benchmark(ix,msg,target)
                result['query_signature']=sha(msg.encode())
                # Direct pointer control only. Never passed to the semantic ranker.
                direct=ix.labels[REF.fullmatch(row['literal'])[1]]
                ok=int(direct==target)
                result['methods']['direct_unmasked']=[(ok,ix.size[direct],1,ok) for _ in KS]
                row[timepoint]=result
            rows.append(row)
        ix.put(label,text)
    assert len(ix.labels)==src['articles'] and ix.chars==src['chars']
    counts.update({'postings':sum(map(len,ix.post.values())),'backward':len(rows),
                   'sentences':len(ix.sent),'unique_terms':len(ix.post)})
    return rows,dict(counts)

def examples(rows,docs):
    out={}
    for t in TIMES:
        for row in rows:
            v=row[t]
            conditions={'no_query_match':not v['terms_seen'],'no_target_match':v['target_zero'] and v['terms_seen'],
                'miss_by_sparse':v['methods']['bm25_scan'][2][0] and not v['methods']['rare8'][2][0],
                'no_target_outside32':v['target_zero'] and row['distance']>32,
                'late_recovery':t=='sentence_end' and v['methods']['bm25_scan'][0][0] and not row['at_reference']['methods']['bm25_scan'][2][0]}
            for key,ok in conditions.items():
                if not ok or t+'_'+key in out:
                    continue
                doc=docs[row['doc']]
                text=doc[row['src']]
                hit=row['offset']+len(row['literal'])
                boundary=re.search('[。！？\n]',text[hit:])
                end=hit+boundary.end() if boundary else len(text)
                cut=hit if t=='at_reference' else end
                out[t+'_'+key]={'doc':row['doc'],'src':row['src'],'gold':row['gold'],'literal':row['literal'],
                    'query':mask(text[:cut]),'target_start':doc[row['gold']][:120],
                    'distance':row['distance'],'terms_seen':v['terms_seen'],
                    'bm25_at_k':[a[0] for a in v['methods']['bm25_scan']],
                    'rare8_at_k':[a[0] for a in v['methods']['rare8']]}
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',type=Path)
    args=parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
        return
    import psutil
    start=time.perf_counter()
    manifest=json.loads(MANIFEST.read_text(encoding='utf8'))
    assert manifest['script_sha256']==sha(Path(__file__).read_bytes())
    checks=[]
    rows=[]
    docs=[]
    sources=[]
    for i,src in enumerate(manifest['sources']):
        raw=getraw(src['url'],src['cache_name'])
        d=parse(raw)
        if body_hash(d)!=src['text_sha256']:
            raise ValueError('Published body changed: '+src['url'])
        if sha(raw)!=src['html_sha256']:
            checks.append(i)
        block,c=measure(src,i,d)
        docs.append(d)
        sources.append(dict(title=src['title'],doc=i,**c,articles=src['articles'],chars=src['chars'],
             top8={t:{key:sum(v[t]['methods'][key][2][0] for v in block) for key in ('bm25_scan','rare8','recent_articles')} for t in TIMES}))
        rows.extend(block)
    corpus={k:sum(d.get(k,0) for d in sources) for k in ('articles','chars','sentences','explicit','backward','same',
        'not_earlier_or_not_found','postings')}
    corpus['documents']=len(sources)
    corpus['documents_with_backward']=sum(bool(d['backward']) for d in sources)
    corpus['distance_bands']={name:sum(lo<=r['distance']<=hi for r in rows) for name,lo,hi in
        [('1-4',1,4),('5-16',5,16),('17-32',17,32),('33-128',33,128),('129+',129,len(rows)*1000)]}
    corpus['eligible_multiref_articles']=sum(n>1 for n in collections.Counter((r['doc'],r['src']) for r in rows).values())
    stats={}
    for t in TIMES:
        stats[t]=summarize(rows,t)
        stats[t]['unique_prefixes']=len(set((r['doc'],r['src'],r[t]['query_signature']) for r in rows))
    groups={'history_gt32':lambda r:r['history']>32,'target_distance_gt32':lambda r:r['distance']>32,
            'civil_code':lambda r:sources[r['doc']]['title']=='中华人民共和国民法典',
            'other_than_civil_code':lambda r:sources[r['doc']]['title']!='中华人民共和国民法典'}
    subgroups={k:summarize([r for r in rows if f(r)],'sentence_end') for k,f in groups.items()}
    summary={'script_sha256':manifest['script_sha256'],'manifest_sha256':sha(MANIFEST.read_bytes()),
        'HTML_changed_but_same_body':checks,'plan':PLAN,'corpus':corpus,'sources':sources,'metrics':stats,
        'sentence_end_subgroups':subgroups,'examples':examples(rows,docs)}
    detail={'columns':['hit_or_touch','selected_characters','selected_units','whole_target_hit'],
            'ks':KS,'rows':rows}
    dump(BASE/'natural_ref_rows.json',detail)
    dump(BASE/'natural_ref_results.json',summary)
    p=psutil.Process()
    resource={'peak_working_set_mib':getattr(p.memory_info(),'peak_wset',0)/1048576,
      'cpu_seconds':time.process_time(),'wall_seconds':time.perf_counter()-start,'python':platform.python_version(),
      'psutil':psutil.__version__,'gpu':False,'process_children':len(p.children()),'script_sha256':manifest['script_sha256'],
      'hashes':{f:sha((BASE/f).read_bytes()) for f in ('natural_ref_results.json','natural_ref_rows.json','natural_ref_sources.json')}}
    dump(BASE/'resource_natural_ref.json',resource)
    print(corpus,resource)
    for t,v in stats.items():
        print(t, {k:v[k] for k in ('queries','zero_overlapping_terms','zero_target_score','sparse_pool_hits',
                     'history_articles','history_chars','source_articles','unique_prefixes')})
        print(v['cost'])
        for k,z in v['methods'].items():
            print(k,[(a['hits'],round(a['chars_per_query'],1)) for a in z])

if __name__=='__main__':
    main()
