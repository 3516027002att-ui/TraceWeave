"""Audit all serialized evidence. Only 'design' is readable before locking/calibration."""
from openhop_protocol import *
from openhop_wire import floor,unquote,quote
from collections import defaultdict
from itertools import islice
import unicodedata

CONTRASTS=[('skim','tiny'),('directed','local'),('directed','undirected'),
           ('skim','heuristic'),('lin29','lin21'),('skim','skimperm'),('directed','skim'),
           ('pairlink','pair0'),('onlylink','only0'),('onlylink','onlyperm'),
           ('only0','directed'),('docpair','skim')]

def loader(smoke):
    if smoke:
        return 'design only',None,{m:{k:{str(a):dict(threshold=(6 if a==10 else 15) if k=='rank' else (.8 if a==10 else .95)) for a in ALPHAS} for k in ['rank','prob','bytes']} for m in CONF}
    lock=frozen()
    blob=(BASE/'openhop_cal.json').read_bytes()
    z=json.loads(blob)
    assert z['sha']==lock and z['unique']>0
    return lock,sha(blob),z['thresholds']

def wilson(x,n):
    if not n:return None
    z=1.959963984540054
    p=x/n
    a=1+z*z/n;b=p+z*z/(2*n);r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(b-r)/a,(b+r)/a]

def summarize(t):
    n=t['n']
    return {**t,'rate':t['all']/n,'interval':wilson(t['all'],n),'micro_recall':t['hit']/max(t['gold'],1),
            **{'avg_'+k:t[k]/n for k in ('ids','bytes','sentences','precision','recall','f1')}}

def clusters(keys):
    n=len(keys);par=list(range(n));titles={}
    def head(i):
        while i!=par[i]:
            par[i]=par[par[i]];i=par[i]
        return i
    for i,ts in enumerate(keys):
        for t in sorted(ts):
            j=titles.setdefault(t,i)
            par[head(j)]=head(i)
    names={}
    return np.array([names.setdefault(head(i),len(names)) for i in range(n)],dtype=np.int32)

def paired(results,keys,untouched,smoke):
    D=np.asarray([[int(row[a])-int(row[b]) for a,b in CONTRASTS] for row in results],dtype=np.float64)
    g=clusters(keys);size=np.bincount(g)
    rng=np.random.default_rng(SEED)
    def bootstrap(a,sizes):
        B=30 if smoke else 3000
        w=np.arange(len(a))
        vals=[]
        for start in range(0,B,40):
            idx=rng.choice(w,size=(min(40,B-start),len(w)),replace=True)
            weights=np.asarray([np.bincount(rr,minlength=len(w)) for rr in idx],dtype=np.float64)
            vals.append((weights@a)/(weights@sizes)[:,None])
        return np.quantile(np.vstack(vals),[.025,.975],axis=0).T.tolist()
    qs=bootstrap(D,np.ones(len(D)))
    gg=np.zeros((len(size),len(CONTRASTS)))
    np.add.at(gg,g,D)
    cs=bootstrap(gg,size)
    contrasts={}
    for j,(a,b) in enumerate(CONTRASTS):
        contrasts[a+' - '+b]=dict(wins=int(sum(D[:,j]>0)),losses=int(sum(D[:,j]<0)),diff=float(np.mean(D[:,j])),
                                  by_question=qs[j],by_gold_title_component=cs[j],
                                  new_titles=float(D[untouched,j].mean()) if any(untouched) else None)
    return dict(groups=len(size),largest=int(max(size)),new_titles=sum(untouched),contrasts=contrasts)

def special(tk):
    rng=random.Random(SEED)
    strings=['','\n','\t','\\','\\n\\r','\r\n','é','e\u0301','\u1100\u1161','！',' ', 'A.N.','we\'re']
    strings.extend(z.content for z in tk.get_added_tokens_decoder().values())
    strings.extend(''.join(rng.choices(strings[:13],k=rng.randrange(1,20))) for _ in range(80))
    c={'title':strings,'sentences':[[s,strings[~i]] for i,s in enumerate(strings)]}
    w=Full(tk,'A\r\n\\n\t?',c)
    ix=list(range(len(w.loc)))
    for n in [0,4,10,32,128,256,1024,50000]:
        rng.shuffle(ix)
        x=greedy(w,ix,(n,4*n))
        z=(x,*w.verify(x)) if len(w.base)<=n and len(w.head.encode())<=4*n else ((),[],'')
        for md in ('eager','lazy','floor'):
            assert lazy(tk,w.q,c,ix,(n,4*n),md)==z
    for s in strings:
        assert unquote(quote(s))==s
    return len(w.loc)

def count(t,sel,gold,ok,num,ids,bs):
    n=len(sel);match=len(gold.intersection(sel)) if ok else 0
    hit=ok and match==num
    p=match/max(n,1);r=match/max(num,1)
    t.update(n=1,all=int(hit),em=int(hit and n==num),hit=match,gold=num,ids=ids,bytes=bs,
             sentences=n,recall=r,precision=p,f1=2*match/max(1,num+n),empty=int(not n),
             over256=int(ids>256 or bs>1024))
    return bool(hit)

def run(smoke=False):
    assert __debug__
    lock,cal,th=loader(smoke)
    tk=tokenizer();models=predictors();lm=linear.load()
    stats=Counter(special_rows=special(tk))
    design=set();seen=set()
    for d in examples('design'):
        assert d['id'] not in seen
        seen.add(d['id'])
        design.update(d['supporting_facts']['title'])
    stats['design_titles']=len(design)
    if smoke:seen.clear()
    rows=defaultdict(Counter);costs=defaultdict(Counter)
    contrast=[];keys=[];new=[];details=[]
    source=islice(examples('design'),32) if smoke else examples('audit')
    for i,d in enumerate(source):
        assert d['id'] not in seen
        seen.add(d['id'])
        q,c=d['question'],d['context']
        W=Full(tk,q,c)
        assert len(W.loc)>0 and len(c['title'])==len(c['sentences'])
        ss=d['supporting_facts']
        assert len(ss['title'])==len(ss['sent_id'])
        labels=set(zip(ss['title'],ss['sent_id']))
        ts=set(ss['title'])
        keys.append(ts);new.append(ts.isdisjoint(design))
        gold,ok=target(d,W.loc)
        assert not ok or len(gold)==len(labels)
        pack=allranks(q,c,models,lm)
        assert simple(q,c)==pack[1]['bm25']
        text=fulltext(q,c)
        aa,bb=W.costs(gold)
        stats.update(n=1,invalid=int(not ok),gold=len(labels),sentences=len(W.loc),docs=len(c['title']),
             gold_pair=int(len(ts)==2),compact_ids=len(native(tk,text)),compact_bytes=len(text.encode()),
             all_ids=W.total[0],all_bytes=W.total[1],head_ids=len(W.base),head_bytes=len(W.head.encode()),
             gold_ids=aa,gold_bytes=bb,non_nfc=int(unicodedata.normalize('NFC',text)!=text),
             empty_sentences=sum(not c['sentences'][a][b] for a,b in W.loc))
        cache={}
        def check(sel):
            if sel not in cache:
                ids,msg=W.verify(sel)
                restored=read(msg.encode().decode())[1]
                kept={(t,b) for (a,b),(t,s) in restored.items()}
                assert not ok or bool(labels<=kept)==bool(gold.issubset(sel))
                cache[sel]=(ids,msg)
                stats.update(whole_checked=1,checked_ids=len(ids),checked_bytes=len(msg.encode()),checked_positions=len(sel))
            return cache[sel]
        if ok:check(tuple(sorted(gold)))
        audit={}
        for b in BUDGETS:
            stats['feasible_'+str(b)]+=int(ok and aa<=b and bb<=4*b)
            cap=(b,4*b);can=len(W.base)<=b and len(W.head.encode())<=4*b
            stats['head_over_'+str(b)]+=int(not can)
            fx=fixed(W,pack,b)
            for name,sel in fx.items():
                ids,msg=check(sel) if can else ([], '')
                assert len(ids)<=b and len(msg.encode())<=4*b and (can or not sel)
                hit=count(rows[str(b)+'/'+name],sel,gold,ok,len(labels),len(ids),len(msg.encode()))
                if hit:assert aa<=b and bb<=4*b
                if b==256:
                    audit[name]=[int(hit),len(ids),len(msg.encode()),list(sel)]
                if name=='skim':
                    for mode in ['eager','lazy','floor']:
                        op=costs[str(b)+'/'+mode]
                        assert lazy(tk,q,c,pack[0]['skim'],cap,mode,op)==(sel,ids,msg)
                        stats['equal_lazy']+=1
        contrast.append({m:z[0] for m,z in audit.items()})
        for name in CONF:
            for k,A in nonconform(q,c,pack[1][name]).items():
                last=set()
                for a in ALPHAS:
                    cut=th[name][k][str(a)]['threshold']
                    sel=selected(pack[0][name],A,cut)
                    assert last.issubset(sel)
                    last=set(sel)
                    ids,msg=check(sel)
                    assert direct(tk,q,c,sel)==(sel,ids,msg)
                    stats['equal_cal']+=1
                    tag='cal/'+name+'/'+k+'/'+str(a)
                    hit=count(rows[tag],sel,gold,ok,len(labels),len(ids),len(msg.encode()))
                    audit[tag]=[int(hit),len(ids),len(msg.encode()),len(sel)]
        details.append([d['id'],int(ok),int(new[-1]),len(labels),audit])
        if (i+1)%400==0:print(i+1,'audit cases',stats['whole_checked'],flush=True)
    out=dict(lock=lock,cal=cal,stats=stats,costs=costs,rows={m:summarize(t) for m,t in sorted(rows.items())},
             paired=paired(contrast,keys,new,smoke))
    if not smoke:
        f=BASE/'openhop_cases.jsonl'
        with f.open('w',encoding='utf8',newline='\n') as o:
            for row in details:o.write(json.dumps(row,separators=(',',':'))+'\n')
        out['cases_sha']=sha(f.read_bytes())
        save('openhop_audit.json',out)
    print(stats)
    print({m:t['all'] for m,t in rows.items() if m.startswith(('256/','cal/'))},flush=True)
    return out
if __name__=='__main__':
    assert sys.argv[1] in ('smoke','audit')
    run(sys.argv[1]=='smoke')
