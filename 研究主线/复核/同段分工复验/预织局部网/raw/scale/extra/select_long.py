"""Research-side supplementary selection before readout."""
from pathlib import Path
import sys,copy
E=Path(__file__).resolve().parent
sys.path.insert(0,str(E.parent))
from corpus import *
def choose(text_,edges,tk,cap=2048):
    e0=[e for e in edges if e['orientation']=='table_first']
    hist=collections.Counter(tuple(e['group'])for e in e0)
    start={max(0,e['src'][0]-o)for e in e0 if hist[tuple(e['group'])]>=2 for o in (0,64,256)}
    best=None;record=None
    for u in sorted(start):
        end=min(len(text_),u+9000)
        pool=[e for e in edges if u<=e['src'][0] and e['dst'][1]<=end]
        if sum(e['orientation']=='table_first'for e in pool)<2:continue
        while True:
            enc=[t.encode(text_[u:end],add_special_tokens=False)for t in tk.values()]
            if max(len(t.ids)for t in enc)<=cap:break
            end=min(u+t.offsets[cap-1][0]for t in enc if len(t.ids)>cap)
        short=text_[u:end]
        visible={tuple(m.span())for m in num.finditer(short)}
        out=[e for e in pool if e['dst'][1]<=end and (e['kind']!='num' or all(tuple(v-u for v in e[j])in visible for j in ('src','dst')))]
        tf=[e for e in out if e['orientation']=='table_first']
        c=collections.Counter(tuple(e['group'])for e in tf)
        n=max(c.values(),default=0)
        if n<2:continue
        c2=collections.Counter((tuple(e['group']),e['key'].split('.')[0])for e in tf)
        score=(n,sum(a*(a-1)//2 for a in c2.values()),len(tf),min(256,min(e['src'][0]for e in tf)-u),-u)
        if best and best>=score:continue
        best=score;rec=copy.deepcopy(out)
        for v in rec:
            for a in ('src','dst'):v[a]=[x-u for x in v[a]]
        record=dict(bounds=[u,end],tokens={k:len(t.ids)for k,t in zip(tk,enc,strict=True)},hash=sha_text(short),edges=rec)
    return record
def work(dest,docs,write):
    tk=tokenizers();out={};data={}
    for k,q in docs.items():
        if q.get('excluded') in ['dev','other_type','duplicate']:continue
        p=D/q['path'];assert sha(p)==q['source']
        s,paras,tab,labels=extract(ET.parse(p).getroot().find('body'))
        edges,drops=candidates(s,paras,tab,labels)
        w=choose(s,edges,tk)
        a=out[k]={i:q[i]for i in ['doi','source','path','title']}
        if not w:a['excluded']='no_group';continue
        a['selection']=w
        prior=q.get('selection')
        def addresses(x):return {tuple(t+x['bounds'][0]for i in ('src','dst')for t in e[i])for e in x['edges'] if e['orientation']=='table_first'}
        a['overlap']=[int(bool(prior)),len(addresses(w)&addresses(prior))if prior else 0,int(prior is not None and w['hash']==prior['hash'])]
        assert w['hash']not in data
        data[w['hash']]=s[slice(*w['bounds'])]
    r=summary(out)
    print(r, 'overlap', [sum(a['overlap'][i]for a in out.values()if 'overlap'in a)for i in range(3)])
    if write:
        (dest/'text').mkdir()
        for k,v in data.items():
            with (dest/'text'/(k+'.txt')).open('xb')as f:f.write(v.encode())
        put(dest/'researcher.json',out)
    assert read(dest/'researcher.json')==out and all(sha(dest/'text'/(k+'.txt'))==k for k in data)
    i=dict(summary=r,order=sorted(data),plan=sha(dest/'design.md'),parent=sha(B/'corpus.py'),source=sha(Path(__file__)),graph=sha(dest/'researcher.json'))
    if write:put(dest/'inventory.json',i)
    assert read(dest/'inventory.json')==i
    print(i['graph'])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    work(E,read(B/'researcher.json'),sys.argv[1]=='write')
