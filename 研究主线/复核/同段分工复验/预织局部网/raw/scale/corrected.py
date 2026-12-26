"""Repair table-element extraction. Score-side only. No model outputs."""
from corpus import *
import copy,sys
from extra.select_long import choose
U=B/'new'
def parse(source):
    root=ET.parse(source).getroot()
    b=root.find('body');assert b is not None
    stats=collections.Counter()
    stats['raw']=len(list(b.iter('table')))
    stats['direct']=len(b.findall('.//table-wrap/table'))
    stats['alt']=len(b.findall('.//table-wrap/alternatives/table'))
    assert not b.findall('.//p//table-wrap')
    assert stats['direct']+stats['alt']==stats['raw'],(source,stats)
    original=[text(p)for p in b.iter('p')]
    for wrap in b.iter('table-wrap'):
        alt=wrap.findall('alternatives/table')
        assert len(alt)+len(wrap.findall('table'))<=1
        if alt:
            ptr=next(x for x in wrap.findall('alternatives')if alt[0]in list(x))
            at=list(wrap).index(ptr);wrap.remove(ptr);wrap.insert(at,alt[0])
    assert original==[text(p)for p in b.iter('p')]
    s,paras,tables,ids=extract(b)
    assert len(tables)==stats['raw'],(source,stats,len(tables))
    assert all(s[p['l']:p['h']]==original[p['p']]for p in paras)
    visible={}
    for w in b.iter('table-wrap'):
        t=w.find('table')
        if t is None:continue
        label=w.get('id')
        rows=list(t.iter('tr'));valid={u for q in t.findall('tbody') for u in q.iter('tr')}
        assert label not in visible
        visible[label]=rows
        cells=[]
        recorded=tables[label]['cells']
        assert sum(len(z.findall('td'))for z in rows)==len(recorded)
        for i,j,r,c in recorded:
            cell=rows[r][c]
            assert cell.tag=='td' and text(cell)==s[i:j]
            if rows[r] in valid:cells.append([i,j,r,c])
            else:stats['outside_tbody']+=1
        stats['tbody']+=len(cells)
        tables[label]['cells']=cells
    edges,drops=candidates(s,paras,tables,ids)
    for e in edges:
        if e['kind']=='num':
            p,label=e['group'];i,j=e['cell']
            assert text(visible[label][i][j])==e['display']
            assert original[p].count(e['key']) or original[p].replace('−','-').count(e['key'])
    return s,edges,stats,drops
def opts(s,edges,tk,orientation):
    if orientation=='short':return select(s,edges,tk)
    if orientation=='table_first':return choose(s,edges,tk)
    assert orientation=='prose_first'
    def flip(e):
        e=dict(e)
        e['orientation']={'table_first':'prose_first','prose_first':'table_first'}.get(e['orientation'],e['orientation'])
        return e
    chosen=choose(s,[flip(e)for e in edges],tk)
    if chosen:chosen['edges']=[flip(e)for e in chosen['edges']]
    return chosen
def build(dest,docs,directions,write,compare=False,exclusions=None):
    tk=tokenizers();stats=collections.Counter();data={};out={};change=collections.Counter()
    for k,q in docs.items():
        orig=q.get('selection')
        a={i:q[i]for i in ['path','doi','source','title','type']}
        if q.get('excluded')in ('dev','other_type','duplicate'):
            out[k]=dict(a,excluded=q['excluded']);continue
        p=D/q['path'];assert sha(p)==q['source']
        s,edges,st,dr=parse(p)
        stats.update(st)
        a.update(tables=dict(st),drops=dr,whole=len(s),total=dict(collections.Counter(z['kind']for z in edges)))
        picks={}
        for orientation in directions:
            pick=opts(s,edges,tk,orientation)
            if not pick:continue
            h=pick['hash'];sub=s[slice(*pick['bounds'])]
            assert sha_text(sub)==h
            if h in picks:
                assert picks[h]['selection']==pick
                picks[h]['directions'].append(orientation);continue
            assert h not in data
            data[h]=sub
            picks[h]=dict(a,selection=pick,directions=[orientation])
        if compare:
            change['same'if orig and orig['hash']in picks else 'changed'if orig and picks else 'lost'if orig else 'new'if picks else 'empty']+=1
        if not picks:
            out[k]=dict(a,excluded='no_window'if edges else 'no_anchor')
        else:
            for value in picks.values():out[k if len(picks)==1 else k+'_'+value['directions'][0]]=value
    r=summary(out)
    r['unique_doi']=len(set(q['doi']for q in out.values() if 'selection'in q))
    print(dest.name,len(docs),dict(stats),dict(change),r,flush=True)
    if write:
        (dest/'text').mkdir()
        for k,v in data.items():
            with (dest/'text'/(k+'.txt')).open('xb')as f:f.write(v.encode())
        put(dest/'researcher.json',out)
    assert read(dest/'researcher.json')==out and all(sha(dest/'text'/(k+'.txt'))==k for k in data)
    inv=dict(summary=r,order=sorted(data),plan=sha(dest/'design.md'),parent=sha(B/'corpus.py'),windows=sha(B/'extra/select_long.py'),source=sha(Path(__file__)),graph=sha(dest/'researcher.json'),stats=dict(stats),change=dict(change),excluded=exclusions)
    if write:put(dest/'inventory.json',inv)
    assert read(dest/'inventory.json')==inv
    print('graph',inv['graph'],flush=True)
def updated(write,tag):
    assert tag in ('correct','correct_long')
    build(B/tag,read(B/'researcher.json'),['short'if tag=='correct'else 'table_first'],write,True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')
    for tag in sys.argv[2:]:updated(sys.argv[1]=='write',tag)
