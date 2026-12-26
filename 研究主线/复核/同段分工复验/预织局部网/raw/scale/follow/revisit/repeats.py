"""OLD PLOS only. Same identifier and verdict across paragraphs are observable proxies for a reuse, never a novelty label."""
import sys, collections, re
from pathlib import Path
R=Path(__file__).resolve().parent
X=R.parent
sys.path.insert(0,str(X))
import graphs as g
from compare_source import qualify
import relations as r
from collections import Counter, defaultdict
G=g.G
groups={'long':G/'dev','hold':G/'test','main':X/'joint','extra':X/'extra/joint'}
def ranges(u):
    """Trim as in old scorer. Offsets are half-open in stripped itertext, not raw bytes."""
    s=g.text(u)
    shift=len(s)-len(s.lstrip())
    refs=[]
    def walk(e,a):
        t=a+len(e.text or '')
        for child in e:
            t=walk(child,t)+len(child.tail or '')
        if e.tag=='xref' and e.get('ref-type')in ('table','fig'):
            refs.append([e.get('ref-type'),e.get('rid'),[a-shift,t-shift],s[a:t]])
        return t
    assert walk(u,0)==len(s)
    return s.strip(),shift,refs
def extract(i,x,t):
    raw=g.text(x).strip()
    if not r.p.ID.search(raw):return []
    s,shift,refs=ranges(x)
    M,C,N=r.candidates(s)
    r.decisions(s,M,C)
    def evidence(m,j):
        c=C[j]
        def tag(ab):
            return [*ab,s[slice(*ab)]]
        return dict(span=tag(c['span']),y=c['y'],neg=[tag(a)for a in c['neg']],qual=[tag(a)for a in c['qual']],
                    scoped=r.scoped(s,m,c),ellipsis=c.get('ellipsis',False))
    out=[]
    for m in M:
        y,jj=m['decisions']['linked']
        if y is None or m['h'] not in t:continue
        cues=[evidence(m,j)for j in jj]
        assert cues and all(c['y']==y for c in cues)
        span=m['span'];a,b=m['chain']
        out.append(dict(p=i,shift=shift,span=span,raw=s[slice(*span)],h=m['h'],line=m['line'],chain=[a,b,s[a:b]],y=y,
                        local=any(c['scoped']for c in cues),every=all(c['scoped']for c in cues),
                        cues=cues,sha=g.sha_text(s),refs=refs,
                        numbers=[[n['span'],s[slice(*n['span'])]]for n in N]))
    return out
def pairs(rows):
    return len({e['p'] for e in rows})>=2
def build_one(q,b):
    tab=q['table']
    assert g.old.table(b)==tab
    t=tab['gold']
    by=defaultdict(list)
    if t:
        for i,x in qualify(b):
            for e in extract(i,x,t):
                by[e['h']].append(e)
    out={}
    for h,z in sorted(by.items()):
        if not pairs(z):continue
        local=[a for a in z if a['local']]
        audit=[a for a in z if a['every']]
        repeat=pairs(local)
        verdicts={a['y'] for a in local}
        stratum='wide_only' if not repeat else 'switch' if len(verdicts)>1 else 'table' if t[h] not in verdicts else 'same'
        out[h]=dict(rows=[a for a in tab['rows']if a['h']==h],expected=t[h],local=repeat,every=pairs(audit),
                    stratum=stratum,mentions=z)
    return out
def build():
    papers=set();result={}
    for wave,folder in groups.items():
        path=folder/'private.json'
        assert g.read(folder/'plan.json')['graph']==g.sha(path)
        graph=g.read(path)
        docs={}
        c=Counter(articles=len(graph))
        for k,q in sorted(graph.items()):
            doi=q['doi'].casefold()
            assert doi not in papers
            papers.add(doi)
            f=g.D/q['path']
            assert g.sha(f)==q['source']
            body=g.ET.parse(f).getroot().find('body')
            data=build_one(q,body)
            if not data:continue
            docs[k]=dict(doi=doi,source=q['source'],path=q['path'],items=data)
            c.update(dict(wide_papers=1,local_papers=int(any(a['local'] for a in data.values()))))
            for h,a in data.items():
                z=[v for v in a['mentions']if v['local']]
                c.update(dict(wide=1,local=int(a['local']),every=int(a['every'])))
                c[a['stratum']]+=1
                if not a['local']:continue
                pp=sorted(set(v['p'] for v in z))
                c.update(dict(occurrences=len(z),paragraph_code=len(pp),later_paragraph_code=len(pp)-1))
                a['new_direct_refs']=[]
                seen=set()
                for i in pp:
                    here={f[1]for v in z if v['p']==i for f in v['refs'] if f[1]}
                    if i!=pp[0]:
                        a['new_direct_refs'].append([i,sorted(here-seen),sorted(here&seen)])
                        c['later_paragraph_with_new_xref']+=bool(here-seen)
                        c['later_paragraph_with_old_xref']+=bool(here&seen)
                    seen.update(here)
        print(wave,dict(c),flush=True)
        result[wave]=dict(source=g.sha(path),counts=dict(c),docs=docs)
    assert len(papers)==1566
    pins={str(p.relative_to(g.S).as_posix()):g.sha(p)for p in [Path(__file__),X/'compare_source.py',X/'graphs.py',X/'relations.py',G/'reference.py',Path(r.p.__file__),Path(r.frame.__file__),g.S/'corpus.py']}
    return dict(pins=pins,waves=result)
def run(write):
    res=build();p=R/'repeats.json'
    if write:g.put(p,res)
    assert g.read(p)==res
    print(g.sha(p))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
