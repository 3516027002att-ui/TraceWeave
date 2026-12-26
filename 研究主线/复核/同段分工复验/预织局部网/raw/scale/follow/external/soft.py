"""Read-only state and text features. No XML, DOI, questions or table supervision."""
import sys, math, re
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import relations as r
from relations import p, Tokenizer
LAYERS = ('12','end')
EXTRA = ('softtext','softnative','softhidden','soft12','softend')
BLOCKS = dict(zip(EXTRA, ((0,), (0,1), (0,1,2,3), (0,1,2), (0,1,3))))
EXPLICIT = re.compile(r'(?i)\b(?:respectively|in that order)\b')
CLAUSE = re.compile(r'(?i)[;；]|\b(?:but|whereas|while|however|conversely|yet|though|although|instead)\b')
EPS = 1e-8

def context(z, s):
    """All candidates in the line, keeping the old pack definitions for reproducibility."""
    M, N = z['mentions'], z['rows']
    lines = defaultdict(list)
    for j, n in enumerate(N):
        candidates = z['clusters'][n['cluster']]['candidates']
        if candidates:
            lines[tuple(M[next(iter(candidates))]['line'])].append(j)
    for (a,b), js in lines.items():
        ids = list(z['clusters'][N[js[0]]['cluster']]['candidates'])
        codes = list(dict.fromkeys(M[i]['h'] for i in ids))
        packs = list(dict.fromkeys(N[j]['cluster'] for j in js))
        per_label = defaultdict(list)
        for j in js: per_label[N[j]['label']].append(j)
        cuts = [a]+[m.end() for m in CLAUSE.finditer(s,a,b)]+[b]
        def cl(q): return sum(t <= q['span'][0] for t in cuts)
        for j in js:
            n = N[j]
            c = z['clusters'][n['cluster']]
            assert list(c['candidates'])==ids
            sn = n['sentence']
            in_sent = [i for i in ids if M[i]['sentence']==sn]
            in_clause = [i for i in in_sent if cl(n)==cl(M[i])]
            peers = [k for k in js if N[k]['sentence']==sn]
            labels = per_label[n['label']]
            phrase=list(dict.fromkeys(M[i]['h'] for i in in_sent))
            cuts_sent=[a]+[m.end() for m in r.SENT.finditer(s,a,b)]+[b]
            explicit=bool(EXPLICIT.search(s,cuts_sent[sn],cuts_sent[sn+1]))
            each=(phrase[peers.index(j)] if explicit and len(peers)==len(phrase)>1
                  and len({N[k]['label'] for k in peers})==1 else None)
            yield dict(j=j, ids=ids, codes=codes, clause=in_clause, sent=in_sent, start=a,
                       explicit=explicit,each=each,peers=peers, labels=labels, packs=packs, cluster=c, js=js)

def text(s, z, q, i):
    M,N = z['mentions'],z['rows']
    j = q['j']; n = N[j]; m = M[i]; c = q['cluster']
    h = m['h']; ids = q['ids']; codes = q['codes']
    a,b = p.between(n['span'],m['span'])
    gap = s[a:b]
    early = m['span'][0]<n['span'][0]
    info = c['candidates'][i]
    d,turn,other,more,space = info['syntax']
    own = len(q['codes'])
    sent_ids = list(dict.fromkeys(M[g]['h'] for g in q['sent']))
    labels = q['labels']; packs = q['packs']
    frac = lambda L, x: (L.index(x)+.5)/len(L)
    rf = frac(codes,h); rel = frac(ids,i)
    pack = frac(packs,n['cluster'])
    label = frac(labels,j)
    loc = frac(q['js'],j)
    def order(L,u):
        return own==len(L) and codes.index(h)==L.index(u)
    ang = lambda x: math.log1p(x)
    # All terms have finite, learnable tradeoffs. No lexical hard restriction.
    return [
        ang(b-a), ang(space), ang(d), ang(turn), ang(other), ang(more),
        i in q['sent'], i in q['clause'], early, gap.count(';')>0,
        bool(r.SPLIT.search(gap)), bool(r.CUE.search(gap)), bool(r.p.ID.search(gap)),
        d==0 and not turn and not other, not info['grade'][-5],
        h==c['ordered'], h==c['parallel'], h==c['parallel'] and len(sent_ids)>1,
        h==c['parallel'] and (not sent_ids or len(sent_ids)>1) and q['explicit'], h==q['each'],
        abs(pack-rf), abs(pack-rel), abs(loc-rf), abs(label-rf), abs(label-rel),
        order(labels,j), n['label'] is not None and order(labels,j),
        order(q['js'],j), order(packs,n['cluster']), len(packs)==len(ids) and ids.index(i)==packs.index(n['cluster']),
        len(q['labels'])>1 and i in q['clause'],
        m['decisions']['linked'][0] is not None,
        bool(r.CUE.search(s[max(q['start'],m['span'][0]-24):m['span'][1]+24])),
        sum(M[k]['h']==h for k in ids)>1,
        early and i in q['sent'], early and i in q['clause'],
        abs(loc-rel)*(len(packs)>=own),
    ]

def native(z, q, i, o):
    n = z['rows'][q['j']]; m = z['mentions'][i]
    t1,t2 = m['tokens']; l1,l2 = n['tokens']
    early = t1<l1
    a,b = (t2,l1) if early else (l2,t1)
    def summarize(node):
        x = node['native']
        if not x:return np.zeros(5)
        return np.array([np.mean([u[1]==u[2] for u in x]),np.mean([u[-1] for u in x]),
             x[-1][-1],math.log1p(x[-1][3]),x[-1][1]==x[-1][2]],dtype=float)
    x,y = summarize(m),summarize(n)
    # Local next-token choices already in the native observation.
    best = o['best']; ids = o['ids']
    vals = set(ids[t1:t2]); number = set(ids[l1:l2])
    return [math.log1p(max(0,b-a)), a<=b, m['prefix'],*m['exact'],
            *x, *np.abs(x-y), *np.multiply(x,y),
            best[l2-1] in vals, best[t2-1] in number,
            len(vals.intersection(best[max(0,l1-5):l2])),len(number.intersection(best[max(0,t1-5):t2])),
            bool(early and best[t2-1] in number)]

def unit(v):
    return v/max(float(np.linalg.norm(v)),1e-12)

def geometry(path, z, layer):
    # A summary across visible raw observations after the entire window. No prefix-only claim.
    nodes=z['mentions']+z['rows']
    out={}
    with np.load(path/'observations.npz',allow_pickle=False) as a:
        hidden=a['h'+layer]; h0=a['h0']
    center=hidden.mean(axis=0,dtype='f8')
    for node in nodes:
        x,y=node['tokens']
        u=hidden[x:y].astype('f8')
        left=hidden[max(0,x-6):x].mean(axis=0,dtype='f8') if x else center
        v=hidden[max(0,x-1)].astype('f8') if x else center
        out[tuple(node['span'])]=np.stack([unit(u[-1]-center),unit(u.mean(0)-center),
            unit(u[-1]-v),unit(u[-1]-u[0]),unit(left-center),
            unit(u[-1]-h0[y-1]),unit(u.mean(0)-left)])
    return out

def hidden(q,z,i,pairs,H,layer):
    j=q['j']; m=z['mentions'][i]; n=z['rows'][j]
    u,v=H[tuple(m['span'])],H[tuple(n['span'])]
    a=pairs[j,i]['a'+layer]; b=q['cluster']['candidates'][i][layer]
    log=lambda y: math.log(max(1e-16,y)) if y is not None else -16.
    early=m['span'][0]<n['span'][0]
    return [a is not None, b is not None, log(a),log(b),log(a)-log(b),
            log(a) if early else 0.,log(a) if not early else 0.,
            *np.einsum('ij,ij->i',u,v),u[0]@v[4],u[4]@v[0],u[2]@v[4],u[4]@v[2]]

def weak_targets(s,z,rows):
    """No reference labels. Only isolated line-local patterns or unambiguous repeated prints."""
    M,N=z['mentions'],z['rows']
    labels={}; seen=defaultdict(set)
    for q in rows:
        j=q['j']; n=N[j]; a,b=n['span']; c=q['cluster']
        if len(q['codes'])<2:continue
        clause={M[k]['h'] for k in q['clause']}
        sent={M[k]['h'] for k in q['sent']}
        if len(sent)==1:
            label=('same_sentence',next(iter(sent)))
        elif len(clause)==1:
            label=('same_clause',next(iter(clause)))
        elif q['each']:
            label=('each',q['each'])
        elif c['parallel'] and len(sent)>=2 and q['explicit']:
            label=('enumeration',c['parallel'])
        elif c['parallel'] and c['parallel']==c['ordered'] and len(sent)>=2:
            label=('two_orders',c['parallel'])
        else:continue
        labels[j]=label
        seen[s[a:b]].add(label[1])
    for q in rows:
        j=q['j']; n=N[j]; a,b=n['span']
        if j in labels or len(q['codes'])<2:continue
        used=seen[s[a:b]]
        if len(used)==1 and used<=set(q['codes']):
            labels[j]=('repeat',next(iter(used)))
    return labels

def prep(path,tk,bloom):
    s=(path/'input.txt').read_bytes().decode()
    z=r.doc(path,tk,bloom)
    o=p.read(path/'output.json')
    pairs={(k['num'],k['h']):k for k in z['pairs']}
    H={level:geometry(path,z,level) for level in LAYERS}
    rows=list(context(z,s));out={}
    for q in rows:
        j,ids=q['j'],q['ids']
        # Per-number centering and scaling allow arbitrary native dimensions, with an absolute floor.
        values=[]
        for i in ids:
            values.append([text(s,z,q,i),native(z,q,i,o),
                           *[hidden(q,z,i,pairs,H[l],l) for l in LAYERS]])
        blocks=[]
        for k in range(4):
            x=np.array([row[k] for row in values],dtype='f8')
            assert np.isfinite(x).all()
            x-=x.mean(0)
            x/=np.maximum(np.sqrt((x*x).mean(0)),[.18,.2,.05,.05][k])
            blocks.append(np.clip(x,-3,3))
        out[j]=(ids,blocks)
    return s,z,rows,out

def concat(blocks,key):
    return np.concatenate([blocks[k] for k in BLOCKS[key]],axis=1)

def cases(path,tk,bloom):
    s,z,rows,out=prep(path,tk,bloom)
    labels=weak_targets(s,z,rows)
    table=[]
    for q in rows:
        j=q['j']
        if j not in labels:continue
        rule,y=labels[j]; ids,blocks=out[j]
        codes=[z['mentions'][i]['h'] for i in ids]
        # Multiple mentions are alternatives. Anchor only the closest compatible mention for training.
        best=min([i for i in ids if z['mentions'][i]['h']==y],
                 key=lambda i:(r.gap(z['mentions'][i]['span'],z['rows'][j]['span']),i))
        a=ids.index(best)
        neg=[i for i,h in enumerate(codes) if h!=y]
        assert neg and len(codes)==len(blocks[0])
        table.append((z['rows'][j]['cluster'],j,rule,codes,a,neg,blocks))
    return table

def solve(x,wt):
    """Ridge logistic pairwise ranking via damped Newton steps, a single fixed penalty."""
    ridge=2.
    w=np.zeros(x.shape[1],dtype='f8')
    loss=lambda w: wt@np.logaddexp(0,-x@w)+.5*ridge*(w@w)
    for it in range(50):
        pr=1/(1+np.exp(np.clip(x@w,-80,80)))
        g=ridge*w-x.T@(pr*wt)
        if np.max(abs(g))<1e-8:break
        d=np.linalg.solve(ridge*np.eye(len(w))+x.T@((pr*(1-pr)*wt)[:,None]*x),g)
        step=1.
        while step>1e-9 and loss(w-step*d)>loss(w)-.0001*step*(g@d):step*=.5
        if step<=1e-9:break
        w-=step*d
    assert np.isfinite(w).all() and np.max(abs(g))<1e-5
    return dict(coef=w.tolist(),features=len(w),loss=float(loss(w)),grad=float(np.max(abs(g))),iterations=it+1)

def fit(tables):
    weights=[];by_name={k:[] for k in EXTRA};counts=Counter();evidence=[]
    for h,table in tables:
        packs=Counter(item[0] for item in table)
        for pack,j,rule,codes,a,neg,blocks in table:
            counts[rule]+=1
            evidence.append([h,j,rule,codes[a],a,len(neg)])
            for k in EXTRA:
                x=concat(blocks,k)
                by_name[k].append(x[a]-x[neg])
            weights.extend([1/(packs[pack]*len(neg))]*len(neg))
    wt=np.array(weights)
    result={k:solve(np.concatenate(by_name[k]),wt) for k in EXTRA}
    return dict(rules=dict(counts),examples=len(evidence),pairs=len(wt),mass=float(wt.sum()),
                evidence=evidence,methods=result)

def select(mentions,scores):
    if not scores:return [None,None],[]
    top=max(v for i,v in scores)
    winners=[i for i,v in scores if top-v<=EPS]
    codes={mentions[i]['h'] for i in winners}
    if len(codes)!=1:return [None,None],winners
    h=next(iter(codes))
    ys={mentions[i]['decisions']['linked'][0] for i in winners}
    assert len(ys)==1
    return [h,next(iter(ys))],winners

def predict(z,out,weights):
    z['methods']=list(r.METHODS)+list(EXTRA)
    for j,n in enumerate(z['rows']):
        n['scores']={}
        for key in EXTRA:
            scores=[]
            if j in out:
                ids,blocks=out[j]
                values=concat(blocks,key)@np.array(weights[key]['coef'])
                scores=[[i,float(v)] for i,v in zip(ids,values,strict=True)]
            n['scores'][key]=scores
            n['picks'][key],wins=select(z['mentions'],scores)
            n['proof'][key]=[wins,sorted({k for i in wins for k in z['mentions'][i]['decisions']['linked'][1]})]
    return z

def run():
    assert __debug__ and sys.argv[1:] in (['bloom'],['standard'],['fit','standard'],['fit','bloom'])
    tk=Tokenizer.from_file('tokenizer.json');tk.no_padding();tk.no_truncation()
    bloom=sys.argv[-1]=='bloom'
    inputs=sorted(Path('data').iterdir())
    pins={k:p.sha(Path(k)) for k in ('soft.py','relations.py','propose.py','frames.py','tokenizer.json')}
    if sys.argv[1]=='fit':
        fitdata=[]
        for path in inputs:
            fitdata.append((path.name,cases(path,tk,bloom)))
        result=fit(fitdata)
        print(len(inputs),result['rules'],result['examples'],result['pairs'],result['mass'],flush=True)
        result.update(training=pins,inputs=[d.name for d in inputs],bloom=bloom,
                      version=np.__version__)
        p.put(Path('out/weights.json'),result)
    else:
        weights=p.read(Path('weights.json'))
        assert weights['training']==pins and weights['version']==np.__version__ and weights['bloom']==bloom
        assert not set(weights['inputs']).intersection(q.name for q in inputs)
        for path in inputs:
            _,z,_,out=prep(path,tk,bloom)
            z=predict(z,out,weights['methods'])
            p.put(Path('out')/(path.name+'.json'),z)
            print(path.name[:10],len(z['rows']),len(z['pairs']),flush=True)
if __name__=='__main__':run()
