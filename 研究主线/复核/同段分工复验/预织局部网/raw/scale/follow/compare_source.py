"""Independent raw census. Neither full-text hits nor broader typography change the sealed test."""
from graphs import *
from collections import Counter
wider=re.compile(r'(?<![\w.−+\-])(?:[+−-][ \t\u00a0]*)?(?:[0-9]+)?\.[0-9]{2,}(?!\w|[.][0-9])')
def qualify(b):
    notprose=set()
    for u in b.iter():
        if u.tag in ('table-wrap','table-wrap-foot','caption','table','disp-formula','fig'):
            notprose.update(u.iter('p'))
        if u.tag=='p':notprose.update(x for x in u.iter('p')if x is not u)
    return [(i,x)for i,x in enumerate(b.iter('p'))if x not in notprose]
def process(q,doc,b,out,c,issues):
    assert q['source']==doc['source'] and q['doi']==doc['doi']
    tab=doc['table']
    assert out['kept']==[[r[k]for k in ('w','row','hcell','cell','h','y')]for r in tab['rows']]
    c.update(dict(articles=1,kept=len(out['kept']),with_rows=bool(out['kept']),selected='hash'in doc))
    allp=list(b.iter('p'));idx={i:(n,mi)for i,n,mi in out['ps']}
    assert len(idx)==len(out['ps'])
    for i,x in enumerate(allp):
        s=text(x).strip();strict=list(num.finditer(s));spans={a.span()for a in strict}
        n,m=idx.get(i,([],[]))
        assert [v[:3]for v in n]==[[*z.span(),z[0].replace('−','-')]for z in strict]
        assert m==[[*z.span(),z[0]]for z in wider.finditer(s)if z.span()not in spans]
    sel=doc.get('alignment',{}).get('paragraphs',[])
    selidx={a['p']:a for a in sel}
    assert len(sel)==len(selidx)
    reached=set();pri=set();miss=set();shadow=[]
    for i,x in qualify(b):
        n,m=idx.get(i,([],[]))
        c['full_strict']+=len(n);c['full_wider_missing']+=len(m)
        good=[e for e in n if e[3]=='eligible']
        primary=len(set(z[5]for z in good))>=2
        if primary:
            pri.add(i);c['primary_full']+=1;c['primary_full_items']+=len(good)
        if i in selidx:
            reached.add(i);g=selidx[i];a=g['span'][0]
            assert [[e['pos'][0]-a,e['pos'][1]-a,e['value'],e['status'],e.get('cell'),e.get('h'),e.get('y')]for e in g['items']]==n
            assert g['primary']==primary
            c['window_strict']+=len(n);c['window_wider_missing']+=len(m)
            c['primary_window']+=int(primary)
            if primary:c['primary_window_items']+=len(good)
            if m:shadow.append([i,m])
        elif primary:
            miss.add(i);c['primary_other_window'if 'hash'in doc else 'primary_not_selected']+=1
    assert set(selidx)==reached
    c['with_primary_full']+=bool(pri)
    c['with_primary_window']+=bool(pri&reached)
    if pri or shadow:issues.append(dict(doi=q['doi'],primary=sorted(pri),matched=sorted(pri&reached),dropped=sorted(miss),wider=shadow))
def run(write,tag):
    folder=X/tag;f=folder/'output/cues.json';l=read(folder/'run.json');r=read(folder/'output/receipt.json')
    assert r['output']==sha(f) and r['source']==sha(folder/'cue.py')==l['outputs']['cue.py']and not r['extra'] and r['unchanged'] and r['exit']==0
    assert r['inputs']==l['inputs']and sha(folder/'run.json')==r['run']
    assert (l['provider'],l['endpoint'],l['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    z=read(f);allres={};i=0;sets={};oldpapers=set()
    for stage in ('dev','test'):
        for doc in read(G/stage/'private.json').values():oldpapers.add(doc['doi'].casefold())
    assert len(oldpapers)==1042
    for wave,root in [('main',X),('extra',X/'extra')]:
        refs=read(root/'joint/private.json');other=read(root/'numeric/private.json')
        assert sha(root/'joint/private.json')==read(root/'joint/plan.json')['graph']
        assert sha(root/'numeric/private.json')==read(root/'numeric/input.json')['graph']
        assert sha(root/'sources.json')==read(root/'source_lock.json')['source']
        c=Counter();issues=[];samples=set();stages={'numeric':set(),'joint':set()}
        for k,q in read(root/'sources.json').items():
            file=D/q['path'];assert sha(file)==q['source']==r['inputs'][f'u{i}.xml']
            b=ET.parse(file).getroot().find('body')
            assert q['doi'].casefold() not in samples|oldpapers
            samples.add(q['doi'].casefold())
            process(q,refs[k],b,z[i],c,issues)
            if 'hash'in refs[k]:stages['joint'].add(k)
            if other[k]['picks']:stages['numeric'].add(k)
            i+=1
        assert samples.isdisjoint(oldpapers)
        oldpapers|=samples
        c['a_and_b']=len(stages['joint']&stages['numeric']);c['a_or_b']=len(stages['joint']|stages['numeric'])
        allres[wave]=dict(counts=dict(c),issues=issues)
        print(wave,dict(c))
    assert len(z)==i==524 and len(oldpapers)==1566
    ans=dict(replay=sha(Path(__file__)),source=sha(folder/'output/receipt.json'),full=allres)
    target=X/'compare_source.json'
    if write:put(target,ans)
    assert read(target)==ans
    print(sha(target))
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')
    run(sys.argv[1]=='write',sys.argv[2])
