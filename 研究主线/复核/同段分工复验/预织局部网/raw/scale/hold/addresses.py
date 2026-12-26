"""Reference-side only. Fixed early decimal queries and a supplemental exact-address set."""
from pathlib import Path
import sys
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent))
from corrected import *
from bisect import bisect_left
def extra(s,edges,tk,way):
    pool=[v for v in edges if v['orientation']==way]
    if not pool:return
    starts={max(0,v['src'][0]-j)for v in pool for j in (0,64,256)}
    by=collections.defaultdict(list)
    for m in num.finditer(s):by[m[0]].append(m.start())
    repeated=[]
    for v in pool:
        a=s[slice(*v['dst'])]
        if a!=s[slice(*v['src'])]:continue
        prior=[k for k in by[a]if v['dst'][0]-9000<=k<v['dst'][0]]
        if len(prior)>=2:
            starts.update(max(0,k-64)for k in prior)
            repeated.append(v)
    if not repeated:return
    best=None;rec=None
    for u in sorted(starts):
        if not any(u<=v['src'][0]and v['dst'][1]<=u+9000 for v in repeated):continue
        end=min(len(s),u+9000)
        while True:
            enc=[t.encode(s[u:end],add_special_tokens=False)for t in tk.values()]
            if max(len(t.ids)for t in enc)<=2048:break
            end=min(u+t.offsets[2047][0]for t in enc if len(t.ids)>2048)
        spans={};hist=collections.Counter()
        for m in num.finditer(s[u:end]):
            spans[m.start()+u,m.end()+u]=hist[m[0]]
            hist[m[0]]+=1
        viable=[e for e in pool if tuple(e['src'])in spans and tuple(e['dst'])in spans]
        n=sum(spans[tuple(e['dst'])]>=2 and s[slice(*e['src'])]==s[slice(*e['dst'])]for e in viable)
        if not n:continue
        score=(n,len(viable),-u)
        if best is not None and score<=best:continue
        best=score
        x=copy.deepcopy(viable)
        for e in x:
            for j in ('src','dst'):e[j]=[a-u for a in e[j]]
        rec=dict(bounds=[u,end],tokens={k:len(t.ids)for k,t in zip(tk,enc,strict=True)},hash=sha_text(s[u:end]),edges=x,repeated=n)
    return rec
def make(write):
    src=read(A/'sources.json')
    assert sha(A/'sources.json')==read(A/'source_lock.json')['source']
    tk=tokenizers();p=A/'numeric'
    if write:(p/'text').mkdir(parents=True)
    private={};texts={};tally=collections.Counter()
    for name,q in src.items():
        x=D/q['path'];assert sha(x)==q['source']
        s,edges,c,dr=parse(x)
        out=private[name]=dict(doi=q['doi'],xml=q['source'],path=q['path'],tables=dict(c),picks={})
        for way in ('prose_first','table_first'):
            for mode in ('base','repeat'):
                pick=opts(s,edges,tk,way)if mode=='base'else extra(s,edges,tk,way)
                if not pick:continue
                pick['edges']=[v for v in pick['edges']if v['orientation']==way]
                code=mode+'_'+way;h=pick['hash']
                raw=s[slice(*pick['bounds'])]
                assert sha_text(raw)==h and (h not in texts or texts[h]==raw)
                texts[h]=raw;out['picks'][code]=pick;tally[code]+=1;tally[code+'_n']+=len(pick['edges'])
                if mode=='repeat':tally[code+'_multiple']+=pick['repeated']
    if write:
        put(p/'private.json',private)
        for h,x in texts.items():
            with (p/'text'/(h+'.txt')).open('xb')as f:f.write(x.encode())
    assert read(p/'private.json')==private and all(sha(p/'text'/(h+'.txt'))==h for h in texts)
    counts={q['hash']:q['tokens']for v in private.values()for q in v['picks'].values()}
    v=dict(plan=sha(A/'numeric.md'),source=sha(A/'source_lock.json'),graph=sha(p/'private.json'),program=sha(Path(__file__)),
           parent=sha(B/'corrected.py'),data=len(src),included=sum(bool(t['picks'])for t in private.values()),counts=dict(tally),
           total={m:sum(t[m]for t in counts.values())for m in K},order=sorted(texts))
    if write:put(p/'input.json',v)
    assert read(p/'input.json')==v
    print(len(texts),{k:w for k,w in v.items()if k not in ('order','parent','source','program','plan')})
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['check'],['write'])
    make(sys.argv[1]=='write')
