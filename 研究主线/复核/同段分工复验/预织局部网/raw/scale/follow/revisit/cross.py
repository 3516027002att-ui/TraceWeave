"""XML census independent of positive paragraph proposals. Keep references distinct from uses."""
import collections,sys,itertools,re,xml.etree.ElementTree as ET
from pathlib import Path
from join import Q,D,read,put,sha
X=Q.parent
sys.path.insert(0,str(X))
from graphs import old,text
from compare_source import qualify
from xref_job import docs
from collections import Counter, defaultdict
def occ(s):
    return [[m.start(),m.end(),m[1]] for m in old.idrx.finditer(s) if not old.sub.match(s[m.end():])]
def records(b):
    body=[];tables=[]
    for i,p in qualify(b):
        refs=[[y.get('ref-type'),y.get('rid'),text(y).strip()]for y in p.iter('xref') if y.get('ref-type')in ('table','fig')]
        hits=occ(text(p).strip())
        if hits or refs:body.append([i,hits,refs])
    for wrap in b.iter('table-wrap'):
        kept=[]
        for j,row in enumerate(wrap.iter('tr')):
            cells=[text(c).strip()for c in row]
            hits=[[i]+a for i,s in enumerate(cells)for a in occ(s)]
            if hits:kept.append([j,cells,hits])
        tables.append([wrap.get('id'),kept])
    return [body,tables,[f.get('id')for f in b.iter('fig')]]
def norm(s):return re.sub(r'\s+','',s.casefold())
def caption(w):
    x=w.find('caption')
    return text(x).strip() if x is not None else None
def analyze(b,t,prior,rec):
    ps,ts,fs=rec
    c=Counter(n=1,paras=len(ps),tables=len(ts),figures=len(fs),rows=sum(len(rows)for _,rows in ts))
    mentions=defaultdict(set);edges=defaultdict(set);rows=defaultdict(list)
    seen=defaultdict(set);pair_seen=set();glob=set()
    linked={};xref_entries=[]
    for p,codes,refs in ps:
        ids={(typ,rid)for typ,rid,value in refs if rid}
        hs={h for a,d,h in codes}
        c.update(dict(mentions=len(codes),references=len(refs),cooccur=int(bool(ids and hs)),possible_pairs=len(ids)*len(hs)))
        for h in hs:
            mentions[h].add(p)
            for k in ids:edges[h,k].add(p)
        for h in sorted(hs):
            for typ,rid in sorted(ids):
                item=(typ,rid)
                key=(h,item)
                c['old_endpoints_new_pair']+=int(h in seen and item in glob and key not in pair_seen)
                c['repeated_pair']+=int(key in pair_seen)
                pair_seen.add(key)
        glob.update(ids)
        for h in hs:seen[h].add(p)
    wraps=list(b.iter('table-wrap'))
    for a in t['rows']:
        i=a['w'];w=wraps[i];tid=a['tid']
        assert ts[i][0]==tid
        tr=list(w.iter('tr'));cells=[text(x).strip()for x in tr[a['row']]]
        assert cells[a['hcell']]==a['marker'] and cells[a['cell']]==a['decision']
        headers=[text(x).strip()for x in tr[0]]
        vals={norm(s):cells[j]for j,s in enumerate(headers)if j<len(cells)and norm(s)and sum(norm(x)==norm(s)for x in headers)==1 and j not in (a['hcell'],a['cell'])}
        rows[a['h']].append(dict(w=i,r=a['row'],tid=tid,y=a['y'],caption=caption(w),values=vals,
                              p=sorted(edges[a['h'],('table',tid)]),unique=bool(tid and sum(u==tid for u,_ in ts)==1)))
    for h,items in rows.items():
        keep=prior.get(h,{}).get('local',False)
        if len({a['w']for a in items})<2:continue
        pairs=[]
        for u,v in itertools.combinations(items,2):
            if u['w']==v['w']:continue
            a=u['values'];b0=v['values']
            differs=sorted(s for s in a.keys()&b0.keys() if norm(a[s])!=norm(b0[s]))
            aligned=sorted(s for s in a.keys()&b0.keys() if norm(a[s])==norm(b0[s])and re.search(r'→|->|⇒|➔',a[s]))
            numeric=[s for s in differs if all(re.search(r'\d\.\d+',x[s])for x in (a,b0))]
            diff_para=u['unique']and v['unique']and any(i!=j for i in u['p']for j in v['p'])
            pairs.append(dict(w=[u['w'],v['w']],same_y=u['y']==v['y'],different_refs=diff_para,
                              path=aligned,different=differs,numerical=numeric))
        assert pairs
        c['code_multi_table']+=1
        c['code_also_local']+=keep
        c['code_multi_paragraph']+=len(mentions[h])>=2
        c['code_explicit_pair']+=any(v['different_refs']for v in pairs)
        c['code_conflict']+=any(not v['same_y']for v in pairs)
        c['code_same_changed']+=any(bool(v['same_y']and v['path']and v['numerical'])for v in pairs)
        linked[h]=dict(ps=sorted(mentions[h]),local=keep,rows=items,pairs=pairs)
    for h,v in prior.items():
        if not v['local']:continue
        oldset=set()
        for p,new,again in v['new_direct_refs']:
            for rid in new:
                hs=sorted(set(e[2]for i,cs,rr in ps if i==p for e in cs))
                kind=sorted(set(e[0]for i,cs,rr in ps if i==p for e in rr if e[1]==rid))
                global_repeat=any(i<p and any(ref[1]==rid for ref in ff)for i,_,ff in ps)
                pair_repeat=any(i<p and any(entry[2]==h for entry in xx)and any(ref[1]==rid for ref in ff)for i,xx,ff in ps)
                same=[u['r'] for u in rows[h]if u['tid']==rid and u['unique']]
                xref_entries.append(dict(p=p,h=h,rid=rid,kind=kind,other_h=[x for x in hs if x!=h],old_address=global_repeat,old_pair=pair_repeat,same_row=same))
    c['multiple_panels']=int(bool(linked))
    c['xref_new_pairs']=len(xref_entries)
    c['xref_new_ids']=len(set(a['rid']for a in xref_entries))
    c['xref_old_address']=sum(a['old_address']for a in xref_entries)
    c['xref_old_pair']=sum(a['old_pair']for a in xref_entries)
    c['xref_match_row']=sum(bool(a['same_row'])for a in xref_entries)
    return c,linked,xref_entries
def run(write):
    dest=Q/'xref1'
    base=read(dest/'run.json');r=read(dest/'output/receipt.json')
    assert (base['provider'],base['endpoint'],base['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert base['exit']==0 and r['exit']==0 and r['unchanged']and not r['extra']and not r.get('aborted')
    assert r['source']==base['outputs']['cue.py']==sha(dest/'cue.py') and r['run']==sha(dest/'run.json')
    assert all(sha(Q/n)==base['files'][n]for n in ('xref.md','xref.txt'))
    assert sha(dest/'output/cues.json')==r['output']and base['inputs']==r['inputs']
    ext=read(dest/'output/cues.json')
    old_data=read(Q/'repeats.json')['waves']
    results={};waves=defaultdict(Counter);n=0
    for i,((wave,k,q,p),rec) in enumerate(zip(docs(),ext,strict=True)):
        assert r['inputs'][f'u{i}.xml']==q['source']
        b=ET.parse(p).getroot().find('body')
        assert records(b)==rec,(wave,k)
        prior=old_data[wave]['docs'].get(k,{}).get('items',{})
        c,links,xref=analyze(b,q['table'],prior,rec)
        waves[wave].update(c)
        if links or xref:
            results[wave+'/'+k]=dict(doi=q['doi'],source=q['source'],link=links,refs=xref)
        n+=1
    assert n==len(ext)==1566
    total=sum(waves.values(),Counter())
    out=dict(program=sha(Path(__file__)),job=sha(Q/'xref_job.py'),reference=sha(Q/'repeats.json'),receipt=sha(dest/'output/receipt.json'),
             counts=dict(total),waves={k:dict(u)for k,u in waves.items()},docs=results)
    f=Q/'cross.json'
    if write:put(f,out)
    assert read(f)==out
    print(sha(f),dict(total))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
