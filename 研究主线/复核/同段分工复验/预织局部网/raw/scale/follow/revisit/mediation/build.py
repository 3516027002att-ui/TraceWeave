"""Private alignment. No model scores or reader predictions."""
from volume import *
import graphs as g

E=M.parents[1]/'external'
import hashlib, json, datetime, os
DEC=re.compile(r'(?<![\w.−+\-])(?:[+−-][ \t\u00a0\u2009\u202f]*)?(?:[0-9]+)?\.[0-9]{2,}(?!\w|[.][0-9])')
def decimal(s):
    for m in DEC.finditer(s):
        v=''.join(m[0].split()).replace('−','-').lstrip('+')
        sign='-'if v.startswith('-')else ''
        body=v[len(sign):]
        yield sign+('0'if body.startswith('.')else '')+body,list(m.span())
def located(s,token):
    pat=r'(?<!\w)'+r'\s+'.join(map(re.escape,token.split()))+r'(?!\w)'
    return [list(r.span())for r in re.finditer(pat,s,re.I)]
def triple(v):
    words=tuple(name(w) for w in ARR.split(v))
    return words if len(words)==3 and all(words)and len(set(words))==3 else None
def materials(batch):
    if batch=='old':
        archive=read(M/'volume.json')
        assert sha(M/'volume.py')==archive['program']and len(archive['docs'])==214
        for wave,k,q,p in x.docs():
            key=wave+'/'+k
            if key in archive['docs']:
                assert q['source']==archive['docs'][key]['source']
                yield key,q,p
        return
    assert batch=='ext'
    assert sha(E/'sources.json')==read(E/'source_lock.json')['source']
    assert sha(E/'lock.json')==read(E/'source_lock.json')['lock']
    prior={q['doi'].casefold() for _,_,q,_ in x.docs()}
    for k,q in sorted(read(E/'sources.json').items()):
        assert q['doi'].casefold()not in prior
        yield k,q,g.D/q['path']
def scope(b):
    for elem in b.iter():
        if elem.tag.startswith('{http://www.w3.org/1999/xhtml}') and elem.tag.split('}')[-1]in ('th','td','tr','table','thead','tbody','tfoot'):
            elem.tag=elem.tag.split('}')[-1]
    wraps=list(b.iter('table-wrap'))
    tid=Counter(t.get('id')for t in wraps)
    table={};pool=False
    for i,t in enumerate(wraps):
        key=t.get('id')
        paths=[];rows={}
        for r,row in enumerate(t.iter('tr')):
            cells=[text(c).strip()for c in row]
            nums=[[n,j,*ab]for j,c in enumerate(cells)for n,ab in decimal(c)]
            cols=[j for j,c in enumerate(cells) if ARR.search(c)]
            codes=[(j,triple(cells[j]))for j in cols if triple(cells[j])]
            pool|=bool(codes)
            code= None
            if len(cols)==1 and codes:
                col,parts=codes[0];code=list(parts)
                paths.append(code)
            rows[r]=dict(code=code,nums=nums)
        if key and tid[key]==1:table[key]=dict(index=i,paths=paths,rows=rows)
    return table,pool,tid
def map_par(raw,refs,tables,tid):
    good=set(tables)&set(refs)
    fail=not all(r and tid[r]==1 for r in refs)
    source=defaultdict(list);chains=[]
    for k in sorted(good):
        t=tables[k];chains.extend(t['paths'])
        for j,row in t['rows'].items():
            for n,c,a,b in row['nums']:
                source[n].append([k,t['index'],j,c,a,b])
    names=sorted(set(u for h in chains for u in h))
    where={k:located(raw,k)for k in names}
    mids=sorted(set(h[1]for h in chains if where[h[1]]))
    found=list(decimal(raw));hist=Counter(n for n,v in found)
    items=[]
    for n,span in found:
        loc=source[n]
        z=dict(n=n,span=span,source=loc)
        why=('refs'if fail else 'repeat_prose' if hist[n]!=1 else 'no_table_num' if not loc else 'repeat_table' if len(loc)>1 else '')
        if not why:
            k,i,j,c,a,b=loc[0]
            path=tables[k]['rows'][j]['code']
            if not path:why='row'
            else:
                left,mid,right=path
                z.update(path=path,competitors=sorted({o[1]for o in chains if o[0]==left and o[2]==right and o[1]!=mid and where[o[1]]}))
                if not where[mid]:why='no_middle'
                elif not(where[right]and where[left]):why='no_end'
                else:why='aligned'
        z['status']=why;items.append(z)
    ready=[a for a in items if a['status']=='aligned']
    primary=len({t['path'][1]for t in ready})>=2
    return dict(keys=refs,items=items,where=where,choices=mids,primary=primary,arrow=bool(ARR.search(raw)))
def record(batch,tk):
    papers={};inputs={};counts=Counter();drops=Counter()
    for key,q,p in materials(batch):
        assert sha(p)==q['source']
        tree=ET.parse(p).getroot()
        assert tree.findtext('front/article-meta/article-id[@pub-id-type="doi"]').strip().casefold()==q['doi'].casefold()
        b=tree.find('body');table,has,ids=scope(b)
        counts['reviewed']+=1
        if not has:assert batch=='ext';continue
        counts['in_pool']+=1
        keep=[];n=0
        for i,u in qualify(b):
            raw=text(u).strip()
            if not MED.search(raw):continue
            drops['cue']+=1
            refs=[a.get('rid')for a in u.iter('xref')if a.get('ref-type')=='table']
            if not refs:drops['no_ref']+=1;continue
            if not DEC.search(raw):drops['no_num']+=1;continue
            rec=dict(p=i)
            keep.append(rec)
            if any(z is not u and z.tag in {'p','table','table-wrap','caption','fig','disp-formula','fn','notes','note','endnote','table-wrap-foot'}for z in u.iter()):
                rec['status']='embedded';drops['embedded']+=1;continue
            lens={m:len(tk[m].encode(raw,add_special_tokens=False).ids)for m in g.K}
            rec['size']=lens
            if max(lens.values())>2048:rec['status']='long';drops['long']+=1;continue
            if n>=4:rec['status']='cap';drops['cap']+=1;continue
            h=g.sha_text(raw);assert h not in inputs or inputs[h][0]==raw
            inputs[h]=(raw,lens)
            n+=1
            rec.update(hash=h,status='kept',**map_par(raw,refs,table,ids))
            counts['paragraphs']+=1
            counts['primary']+=int(rec['primary'])
            counts['arrow']+=int(rec['arrow'])
            drops.update(a['status']for a in rec['items'])
            counts['rival']+=int(any(a['status']=='aligned' and a['competitors']for a in rec['items']))
        counts['included']+=int(n>0)
        counts['primary_docs']+=int(any(a.get('primary')for a in keep))
        papers[key]=dict(doi=q['doi'],digest=q['source'],paragraphs=keep)
    assert len({d['doi'] for d in papers.values()})==len(papers)
    return papers,inputs,dict(counts),dict(drops)
def pins():
    return {p.name:sha(p)for p in (M/'protocol.md',M/'build.py',M/'volume.py',M/'volume.json',M/'catalogue_job.py',M.parent/'xref_job.py',M.parents[1]/'compare_source.py',M.parents[2]/'corpus.py')}
def run_batch(batch,write):
    dst=M/batch;t=dst/'text'
    if batch=='ext':assert read(M/'old/plan.json')['pins']==pins()
    tk=g.tokenizers()
    docs,inputs,c,d=record(batch,tk)
    lock=dst/'plan.json'
    if write:
        t.mkdir(parents=True)
        put(dst/'private.json',docs)
        for h,(s,_)in inputs.items():
            with (t/(h+'.txt')).open('xb')as file:file.write(s.encode())
    assert read(dst/'private.json')==docs
    assert set(a.name for a in t.iterdir())=={h+'.txt' for h in inputs}
    assert all(sha(t/(h+'.txt'))==h for h in inputs)
    plen={m:sum(z[m] for s,z in inputs.values())for m in g.K}
    digest=sha(M/'volume.json') if batch=='old'else sha(E/'source_lock.json')
    obj=dict(pins=pins(),source=digest,batch=batch,graph=sha(dst/'private.json'),order=sorted(inputs),tokens=plen,files={},counts=c,ledger=d)
    if write:put(lock,obj)
    assert read(lock)==obj
    print(sha(lock),len(inputs),c,d,plen)
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')and sys.argv[2]in ('old','ext')
    run_batch(sys.argv[2],sys.argv[1]=='write')
