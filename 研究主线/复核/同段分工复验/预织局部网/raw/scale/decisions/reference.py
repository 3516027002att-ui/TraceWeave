"""Publication-side reference only. No output or model state access."""
from pathlib import Path
import sys
G=Path(__file__).resolve().parent;sys.path.insert(0,str(G.parent))
from corpus import *
from source_audit import ranges
idrx=re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
sub=re.compile(r'^(?:[-‐–]\d|\([a-f]\d?\))')
verdict=re.compile(r'(?i)(?:not\s+)?(?:accept(?:ed)?|support(?:ed)?|reject(?:ed)?|yes|no|confirmed|valid(?:ated)?)\.?')
word=re.compile(r'(?i)\b(?:support(?:s|ed|ing)?|reject(?:s|ed|ing|ion)?|confirm(?:s|ed|ing|ation)?|accept(?:s|ed|ing|ance)?|validat(?:e|ed|es|ing|ion)|unsupported|unconfirmed|insignificant|significant)\b')
denial=re.compile(r"(?i)\b(?:no|not|fail(?:ed|s|ure)?|reject\w*|unsupported|unconfirmed|insignificant|cannot|without)\b|n['’]t\b")
def sign(v):
    s=' '.join(v.lower().rstrip('.').split())
    if s in {'not supported','not support','not accepted','not accept','not confirmed','not valid','not validated','reject','rejected','no'}:return -1
    if s in {'supported','support','accept','accepted','confirmed','valid','validated','yes'}:return 1
def table(b):
    accepted=[];dropped=[];keep=[];known=collections.defaultdict(set)
    for i,w in enumerate(b.iter('table-wrap')):
        rows=[]
        for j,r in enumerate(w.iter('tr')):
            cells=[text(c).strip()for c in r]
            identifiers=[(idx,m[1],bool(sub.match(s[m.end():]))) for idx,s in enumerate(cells)for m in idrx.finditer(s)]
            if not identifiers:continue
            dec=[(k,s,sign(s))for k,s in enumerate(cells)if verdict.fullmatch(s)]
            skip='label'if len(identifiers)!=1 or identifiers[0][2] else 'decision' if len(dec)!=1 or dec[0][-1]is None else 'joint'if identifiers[0][0]==dec[0][0]else None
            if skip:dropped.append([i,j,skip]);continue
            a,h,_=identifiers[0];z,raw,y=dec[0]
            # An H number embedded in prose is still an address, not a claim of semantic equivalence.
            rows.append(dict(w=i,tid=w.get('id'),row=j,hcell=a,cell=z,h=h,marker=cells[a],decision=raw,y=y))
        if len({x['h']for x in rows})<2:
            dropped.extend([[x['w'],x['row'],'few']for x in rows]);continue
        for x in rows:known[x['h']].add(x['y'])
        accepted.extend(rows)
    return dict(rows=accepted,discarded=dropped,conflicts=sorted(h for h,y in known.items()if len(y)>1),gold={h:next(iter(y))for h,y in known.items()if len(y)==1})
def docs(kind):
    if kind=='dev':
        for x in ('dev','test'):
            p=B/'long'/x/'private.json';assert sha(p)==read(p.parent/'input.json')['graph']
            for k,v in read(p).items():yield x+'_'+k,v
    else:
        assert kind=='test'
        p=G/'sources.json';assert sha(p)==read(G/'source_lock.json')['source']
        yield from read(p).items()
def document(q,tk):
    f=D/q['path'];assert sha(f)==q['source']
    b=ET.parse(f).getroot().find('body')
    ref=table(b)
    out={k:q[k]for k in ('doi','path','source')};out['table']=ref
    def drop(why):
        out['reason']=why
        return out,None
    if len(ref['gold'])<2:return drop('few_table')
    if any(p.find('.//table-wrap')is not None or p.find('.//fig')is not None for p in b.iter('p')):return drop('in_p')
    if any(not w.get('id')for w in b.iter('table-wrap')):return drop('missing_id')
    ps=list(b.iter('p'));nums={p:i for i,p in enumerate(ps)}
    bars=0;bounds={};skip=set()
    for node in b.iter():
        if node.tag in ('table-wrap','fig','caption','table-wrap-foot','table','disp-formula'):
            bars+=1
            skip.update(node.iter('p'))
        if node.tag=='p':
            bounds[nums[node]]=bars
            skip.update(c for c in node.iter('p')if c is not node)
    raw,pos=ranges(b);paras=[]
    for j,p in enumerate(ps):
        if j not in pos or p in skip:continue
        lo,hi=pos[j];s=raw[lo:hi]
        assert s==text(p).strip()
        ms=[m for m in idrx.finditer(s)if not sub.match(s[m.end():])]
        codes=[m[1]for m in ms]
        if not codes or not word.search(s):continue
        cues=[m.group().lower()for m in word.finditer(s)]
        multiple=len(set(codes))>=2 and bool(denial.search(s)) and len(cues)>1 and any(not denial.match(w)for w in cues)
        paras.append(dict(p=j,a=lo,b=hi,bar=bounds[j],both=multiple,h=codes))
    if not paras:return drop('no_prose')
    best=None;chosen=None
    for t,r in enumerate(paras):
        for end,w in enumerate(paras[t:],start=t):
            if w['bar']!=r['bar']:break
            a,z=r['a'],w['b']
            x=raw[a:z];pp=paras[t:end+1]
            names=[c for p in pp for c in p['h']]
            score=(sum(v['both']for v in pp),len(set(names)),len(names),-len(x),-a)
            if best and score<=best:continue
            lens={m:len(k.encode(x,add_special_tokens=False).ids)for m,k in tk.items()}
            if max(lens.values())>2048:break
            if min(lens.values())<2:continue
            best=score;chosen=(a,z,pp,lens)
    out['eligible']=len(paras)
    if not best:return drop('too_long')
    a,z,pp,lens=chosen
    unit=raw[a:z]
    use=[]
    for j in pp:
        lo,hi=j['a']-a,j['b']-a
        s=unit[lo:hi];assert s==text(ps[j['p']]).strip()
        for m in idrx.finditer(s):
            if sub.match(s[m.end():]):continue
            have=dict(p=j['p'],b=[lo,hi],span=[lo+m.start(),lo+m.end()],h=m[1],y=ref['gold'].get(m[1]))
            use.append(have)
    assert [v['h']for v in use]==[h for v in pp for h in v['h']]
    out.update(hash=sha_text(unit),bounds=[a,z],n=lens,uses=use)
    return out,unit
def graph(kind,write):
    target=G/kind
    if write:(target/'text').mkdir(parents=True)
    tk=tokenizers()
    store={};texts={};cnt=collections.Counter();tokens=collections.Counter()
    for name,q in docs(kind):
        v,t=document(q,tk)
        store[name]=v
        cnt[v.get('reason','selected')]+=1
        if t is None:continue
        h=v['hash'];assert h not in texts
        texts[h]=t
        if write:
            with (target/'text'/(h+'.txt')).open('xb')as fp:fp.write(t.encode())
        assert sha(target/'text'/(h+'.txt'))==h
        tokens.update(v['n']);u=v['uses']
        cnt['mentions']+=len(u);cnt['covered']+=sum(r['y']is not None for r in u)
        roots={z['p']for z in u}
        present=[p for p in roots if {r['y']for r in u if r['p']==p} >= {-1,1}]
        cnt['mixed_papers']+=int(bool(present));cnt['mixed_paras']+=len(present)
    assert len(store)==len({v['doi']for v in store.values()})
    if kind=='test':
        assert not {v['doi']for v in store.values()}&{v['doi']for _,v in docs('dev')}
        assert not set(texts)&set(read(G/'dev/plan.json')['order'])
    file=target/'private.json'
    if write:put(file,store)
    assert read(file)==store
    rec=dict(kind=kind,sources=len(store),files={p.name:sha(p)for p in [G/'sample.md',G/'design.md',G/'reference.py',B/'corpus.py',B/'source_audit.py']},graph=sha(file),order=sorted(texts),tokens=dict(tokens),counts=dict(cnt))
    if write:put(target/'plan.json',rec)
    assert rec==read(target/'plan.json')
    print(kind,rec['graph'],cnt,tokens)
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')and sys.argv[2]in ('dev','test')
    graph(sys.argv[2],sys.argv[1]=='write')
