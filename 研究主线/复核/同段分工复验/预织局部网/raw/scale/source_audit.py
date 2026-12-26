"""Post-seal audit. XML character positions, shared passages and truncation, without changing a batch."""
from corrected import *
L=B/'long'; A=B/'hold'
def ranges(b):
    for w in b.iter('table-wrap'):
        for alt in w.findall('alternatives'):
            if alt.find('table')is not None:
                i=list(w).index(alt);w.remove(alt);w.insert(i,alt.find('table'))
    s,ps,_,_=extract(b)
    paras=list(b.iter('p'));number={p:i for i,p in enumerate(paras)}
    data={}
    def mark(e,i):
        x=i+len(e.text or '')
        for c in e:x=mark(c,x)+len(c.tail or '')
        if e.tag=='p':
            assert text(e)==s[i:x]
            raw=text(e);u=i+len(raw)-len(raw.lstrip())
            if raw.strip():data[number[e]]=(u,u+len(raw.strip()))
        return x
    for r in ps:assert mark(paras[r['p']],r['l'])==r['h']
    return s,data
def evidence(texts):
    lines=collections.defaultdict(set)
    for doi,docs in texts.items():
        for x in docs:
            for p in x.splitlines():
                t=' '.join(p.casefold().split())
                if len(t)>=120:lines[sha_text(t)].add(doi)
    return lines
def compare(train,test):
    x=evidence(train);y=evidence(test)
    return dict(train=len(train),test=len(test),doi=sorted(set(train)&set(test)),lines=[len(x),len(y)],
        shared={k:[sorted(x[k]),sorted(y[k])]for k in sorted(set(x)&set(y))})
def inspect(write):
    nested={};kinds={};contents={};cross={}
    for kind in ('dev','test'):
        docs=read(L/kind/'private.json')
        counts=collections.Counter()
        texts=collections.defaultdict(list);full=collections.defaultdict(list)
        for k,v in docs.items():
            f=D/v['path'];assert sha(f)==v['source']
            b=ET.parse(f).getroot().find('body');pars=list(b.iter('p'))
            s,at=ranges(b)
            full[v['doi']].append(s)
            index={q:j for j,q in enumerate(pars)}
            inners=[(i,index[q])for i,p in enumerate(pars)for q in p.iter('p')if q is not p]
            if inners:
                nested[k]=dict(doi=v['doi'],kind=kind,original=v.get('reason','included'),pairs=[[i,j,at.get(i),at.get(j)]for i,j in inners])
                for i,j in inners:
                    if i in at and j in at:assert at[i][0]<=at[j][0]<at[j][1]<=at[i][1]
            if v['doi']=='10.1371/journal.pone.0307328':
                a,z=at[17];assert s[a:z].startswith('H3: Digital financial inclusion')and at[16][0]<a<z<=at[16][1]
                assert s.find(s[a:z],at[16][1])<0 and v['reason']=='paragraph_missing'
                nested[k]['recovered']={str(i):list(at[i])for i in (9,13,17,19,29,36,48,71,72,92)}
            if 'hash'not in v:continue
            u,w=v['bounds'];assert sha_text(s[u:w])==v['hash']
            texts[v['doi']].append(s[u:w]);counts['docs']+=1
            for prop in (*v['defs'].values(),*v['refs']):
                counts['blocks']+=1
                assert list(at[prop['p']])==[a+u for a in prop['block']],(k,prop['p'])
                assert s[slice(*[a+u for a in prop['label']])]==prop['raw']
        kinds[kind]=dict(counts)
        contents[kind]=texts;contents[kind+'_whole']=full
    cross['long']=compare(contents['dev'],contents['test'])
    cross['whole']=compare(contents['dev_whole'],contents['test_whole'])
    dev=collections.defaultdict(list);test=collections.defaultdict(list)
    for x in read(B/'new/researcher.json').values():
        if 'selection'in x:
            h=x['selection']['hash'];p=B/'new/text'/(h+'.txt');assert sha(p)==h
            dev[x['doi']].append(p.read_bytes().decode())
    assert sum(map(len,dev.values()))==158
    first={};miss=[];allmarks=collections.defaultdict(list)
    for k,v in read(A/'numeric/private.json').items():
        if not v['picks']:continue
        f=D/v['path'];assert sha(f)==v['xml']
        s,edges,_,_=parse(f)
        for group,p in v['picks'].items():
            u,w=p['bounds'];raw=s[u:w];assert sha_text(raw)==p['hash']
            test[v['doi']].append(raw)
            count=first.setdefault(group,collections.Counter())
            for e in p['edges']:
                count['n']+=1
                rel=[x for x in edges if x['kind']=='num'and x['group']==e['group']and x['orientation']==e['orientation']]
                true=min(x['dst'][0]for x in rel)
                shown=min(x['dst'][0]+u for x in p['edges']if x['group']==e['group'])
                dest=e['dst'][0]+u
                assert len([x for x in rel if x['dst'][0]==dest and x['src'][0]==e['src'][0]+u])==1
                key=(group,v['doi'],dest)
                allmarks[key].append([k,p['hash'],e['group']])
                count['true']+=int(dest==true);count['local']+=int(dest==shown)
                if dest==shown and true!=shown:
                    assert true<shown
                    miss.append([group,k,p['hash'],e['group'],e['dst'],true,shown])
    cross['numeric']=compare(dev,test)
    for data in cross.values():assert not data['doi']
    multis=[(list(k),v) for k,v in allmarks.items()if len(v)>1]
    out=dict(program=sha(Path(__file__)),files={p.relative_to(B).as_posix():sha(p)for p in [B/'corrected.py',B/'corpus.py',A/'numeric/private.json',B/'new/researcher.json',L/'dev/private.json',L/'test/private.json']},cross=cross,kinds=kinds,nested=nested,first=first,early_missing=miss,duplicate=multis)
    out=json.loads(json.dumps(out))
    file=B/'source_audit.json'
    if write:put(file,out)
    assert read(file)==out
    print(sha(file),kinds,len(nested),{k:(q['train'],q['test'],len(q['doi']),len(q['shared'])) for k,q in cross.items()},first,len(miss),len(multis))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    inspect(sys.argv[1]=='write')
