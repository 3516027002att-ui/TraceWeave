"""Publication-side graphs for two disjoint tasks on the same release. No model outputs."""
from pathlib import Path
import sys
X=Path(__file__).resolve().parent
S=X.parent;G=S/'decisions';A=S/'hold'
sys.path[:0]=[str(G),str(S)]
import reference as old
from corrected import parse,opts
from corpus import *
import datetime
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def frozen():
    return {p.relative_to(S).as_posix():sha(p) for p in
       [X/n for n in ['sample.md','collect_more.py','design.md','reference_plan.md','graphs.py']]+
       [S/n for n in ['corpus.py','corrected.py','source_audit.py','extra/select_long.py','decisions/reference.py','decisions/design.md','decisions/sample.md','decisions/transfer.md','decisions/source_lock.json','hold/numeric.md','hold/features.md']]}
def check_ref():
    p=read(X/'pre.json');assert frozen()==p['pins']
def decimals(s):
    return [(m[0].replace('−','-'),list(m.span()))for m in num.finditer(s)]
def alignment(q,s):
    f=D/q['path'];assert sha(f)==q['source']
    body=ET.parse(f).getroot().find('body')
    raw,pids=old.ranges(body);a,z=q['bounds']
    assert raw[a:z]==s and sha_text(s)==q['hash']
    rows={(r['w'],r['row']):r for r in q['table']['rows']}
    records=collections.defaultdict(list)
    skip=set()
    for elem in body.iter():
        if elem.tag in ('table-wrap','fig','caption','table-wrap-foot','table','disp-formula'):skip.update(elem.iter('p'))
        if elem.tag=='p':skip.update(y for y in elem.iter('p')if y is not elem)
    for w,t in enumerate(body.iter('table-wrap')):
        for i,row in enumerate(t.iter('tr')):
            for j,cell in enumerate(row):
                for v,(l,r)in decimals(text(cell)):
                    records[v].append([w,i,j,l,r])
    ps=list(body.iter('p'));witness=[];stats=collections.Counter()
    for p,(l,r)in sorted(pids.items()):
        if not (a<=l<r<=z) or ps[p] in skip:continue
        u=raw[l:r];assert u==text(ps[p]).strip()
        codes=[(m[1],[l-a+m.start(),l-a+m.end()])for m in old.idrx.finditer(u)if not old.sub.match(u[m.end():])]
        visible={h for h,_ in codes}
        nums=decimals(u);hist=collections.Counter(v for v,_ in nums)
        group=dict(p=p,span=[l-a,r-a],codes=codes,items=[])
        for v,(ii,jj) in nums:
            cells=records.get(v,[])
            status=('no_table' if not cells else 'repeat_table' if len(cells)>1 else 'repeat_paragraph' if hist[v]!=1 else 'no_decision' if tuple(cells[0][:2]) not in rows else None)
            item=dict(value=v,pos=[ii+l-a,jj+l-a])
            if status is None:
                rec=rows[tuple(cells[0][:2])]
                h=rec['h'];y=q['table']['gold'].get(h)
                status=('conflict' if y is None else 'few_mentioned' if len(visible)<2 else 'not_visible' if h not in visible else 'eligible')
                item.update(h=h,y=y,tid=rec['tid'],cell=cells[0],decision=rec['cell'],idcol=rec['hcell'])
            item['status']=status;stats[status]+=1
            group['items'].append(item)
        if not nums:continue
        good=[w for w in group['items']if w['status']=='eligible']
        group['primary']=len({w['h']for w in good})>=2
        group['mixed']=len({w['y']for w in good})>=2
        assert not group['mixed']or group['primary']
        witness.append(group)
    return dict(paragraphs=witness,counts=dict(stats))
def choose_a(r,tk):
    path=D/r['path'];assert sha(path)==r['source']
    q=dict(doi=r['doi'],path=r['path'],xml=r['source'],picks={})
    if ET.parse(path).getroot().findall('.//body//p//table-wrap'):
        q['reason']='nested';return q,None
    s,edges,stats,skip=parse(path)
    q.update(tables=dict(stats),drops=skip)
    es=[e for e in edges if e['orientation']=='table_first']
    q['whole_edges']=len(es);q['whole_groups']=len(set(tuple(e['group'])for e in es))
    if len(es)<2:q['reason']='few';return q,None
    sel=opts(s,edges,tk,'table_first')
    if not sel:q['reason']='no_window';return q,None
    sel['edges']=[e for e in sel['edges']if e['orientation']=='table_first']
    for e in sel['edges']:
        j=sel['bounds'][0]+e['dst'][0]
        other=[u for u in es if u['group']==e['group']]
        e['earlier_whole']=sum(u['dst'][0]<j for u in other)
        assert len([r for r in other if r['dst'][0]==j and r['cell']==e['cell']])==1
    q['picks']['base_table_first']=sel
    return q,s[slice(*sel['bounds'])]
def run(mode,write):
    check_ref();assert mode in ('a','b')
    p=X/('numeric'if mode=='a'else 'joint')
    source=read(X/'source_lock.json')
    assert source['source']==sha(X/'sources.json')
    src=read(X/'sources.json');tk=tokenizers()
    old_doi=set();hashes=set()
    for stage in ('dev','test'):
        chunks=read(G/stage/'private.json')
        old_doi.update(q['doi']for q in chunks.values())
        hashes.update(q['hash']for q in chunks.values()if 'hash'in q)
    assert not old_doi.intersection(z['doi']for z in src.values())
    for k in (G/'numeric/input.json',A/'numeric/input.json',S/'new/inventory.json'):hashes.update(read(k)['order'])
    lim=150 if mode=='a'else 180
    docs={};raw={};cnt=collections.Counter();tok=collections.Counter()
    if write:(p/'text').mkdir(parents=True)
    for k,r in sorted(src.items(),key=lambda kv:sha_text(kv[1]['doi'].lower())):
        q,t=choose_a(r,tk)if mode=='a'else old.document(r,tk)
        docs[k]=q
        if t is None:cnt['skip_'+q['reason']]+=1;continue
        if len(raw)>=lim:
            if mode=='a':q['picks']={}
            else:
                for key in ('hash','uses','n','bounds'):q.pop(key,None)
            q['reason']='cap';cnt['skip_cap']+=1;continue
        h=sha_text(t);assert h not in hashes and h not in raw
        if mode=='a':
            sel=q['picks']['base_table_first']
            assert sel['hash']==h
            cnt['base_table_first']+=1;cnt['base_table_first_n']+=len(sel['edges']);tok.update(sel['tokens'])
        else:
            q['alignment']=alignment(q,t)
            cnt['selected']+=1;tok.update(q['n'])
        raw[h]=t
        f=p/'text'/(h+'.txt')
        if write:
            with f.open('xb')as w:w.write(t.encode())
        assert sha(f)==h
    assert len(raw) and sum(v for k,v in cnt.items()if k.startswith('skip_'))+len(raw)==len(src)
    assert set(raw)=={z.stem for z in (p/'text').iterdir()}
    data=json.loads(json.dumps(docs,ensure_ascii=False))
    if write:put(p/'private.json',data)
    assert read(p/'private.json')==data
    plan=dict(graph=sha(p/'private.json'),order=sorted(raw),counts=dict(cnt),tokens=dict(tok),total=dict(tok),included=len(raw),source=sha(X/'source_lock.json'),pre=sha(X/'pre.json'),files={})
    target=p/('input.json'if mode=='a'else 'plan.json')
    if write:put(target,plan)
    assert read(target)==plan
    print(mode,plan['graph'],cnt,tok,flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['pin']:put(X/'pre.json',dict(utc=now(),pins=frozen()))
    elif sys.argv[1]in ('write','check'):run(sys.argv[2],sys.argv[1]=='write')
    else:raise ValueError()
