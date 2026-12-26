"""Reuse two pre-existing state families. A is post-hoc. B splits on the irrelevant selector."""
from probe import B,K,get,put,sha,separator,E,U,V,Y,np,sys,psutil
import re,time,itertools,math,importlib.util
from collections import defaultdict,Counter
D=B.parent/'指代四模型'
def pins():
    files=[B/n for n in ['separate.py','separate.md','probe.py','probe_score.py','probe.plan.json','probe.scores.json','probe.lock.json','transfer.py']]
    files.extend([D/n for n in ['seal.json','literal.py','cases.json','design.md',*[k+'.guard.json'for k in K]]])
    files.append(D.parent/'后三类补取'/'w19.xml')
    return {p.relative_to(D.parent).as_posix():sha(p) for p in files}
def sign(x):
    return 1 if x>E else -1 if x< -E else 0
def part_a(k,data):
    assert get('probe.lock.json')['output']==sha(B/'probe.scores.json')
    out={}
    for tag,z in data[k]['values']['first12'].items():
        vec={n:np.array(v['scores']['both']) for n,v in z.items()}
        assert all(v['margin']>E for v in z.values())
        g=vec['ask']
        a,b,c,r=[float(q@g/4) for q in (np.ones(4),U,V,Y)]
        assert np.max(np.abs(g-(a+U*b+V*c+Y*r)))<1e-12
        gap=min(g[Y>0])-max(g[Y<0])
        assert abs(gap/2-(r-max(abs(b),abs(c))))<1e-12
        assert abs(min((g-a)*Y)-(r-abs(b)-abs(c)))<1e-12
        def hits(col):
            return sum(int(sign(v)==y)for v,y in zip(col,Y,strict=True))
        x=[sign(v)for v in vec['group']]
        y=[sign(v)for v in vec['verb']]
        prod=[u*v for u,v in zip(x,y,strict=True)]
        out[tag]=dict(direct=hits(g),center=hits(g-a),name=hits((g-g[[2,3,0,1]])/2),
            verb=hits((g-g[[1,0,3,2]])/2),product=hits(prod),
            fields=sum(int(l==p and m==q)for l,m,p,q in zip(x,y,U,V,strict=True)),
            gap=float(gap),a=a,b=b,c=c,r=r,low_max=float(max(g[Y<0])),high_min=float(min(g[Y>0])))
    return dict(answers=out,counts={key:sum(row[key]for row in out.values())for key in ['direct','center','name','verb','product','fields']},
        adjustable=sum(r['gap']>2*E for r in out.values()),min_gap=min(r['gap']for r in out.values()),max_gap=max(r['gap']for r in out.values()),
        pooled_gap=min(r['high_min'] for r in out.values())-max(r['low_max']for r in out.values()))
def index():
    assert sha(D/'cases.json')=='e7dc3e355a0d6da6b3c9ce8ec6b8e9907e48a2586d38c48aeb76424d002cc1cc'
    assert sha(D/'seal.json')=='74638f8c6e0350a4136a0cac02d8b870c863f7553a017fecaaaf03077049c3ed'
    c=get(D/'cases.json')
    assert c['source']==sha(D.parent/'后三类补取'/'w19.xml')
    spec=importlib.util.spec_from_file_location('lit',D/'literal.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    obs={}
    for i,s in enumerate(c['texts']):
        if 'under consideration are'not in s or 'one of the two'in s:continue
        a,b=s.split('under consideration are ')[1].split('. In the literature,')
        pair=a.split(' and ')
        assert sorted(pair)==sorted(c['names'])
        y,z=re.findall(r'the (former|latter)',b)
        code=''.join(['0' if pair[0]==c['names'][0]else '1','0'if y=='former'else '1','0'if z=='former'else '1'])
        assert code not in obs
        names=m.extract(s)
        ref=[1 if names[key]==c['names'][0]else -1 for key in ('literature','use')]
        sig=[1-2*int(a)for a in code]
        assert ref==[sig[0]*sig[1],sig[0]*sig[2]]
        gold=c['metadata'][i]
        assert code==gold['key'][1:] and ref==[1-2*gold[key] for key in ('literature','use')]
        obs[code]=dict(i=i,ref=ref,factors=sig,stops=[s.index('. In the literature'),s.index('. In this paper'),len(s)-1])
    assert len(obs)==8
    return obs
def prepare(k,obs):
    g=get(D/(k+'.guard.json'))
    assert g['status']=='ok' and not g['exit']and g['seal']==sha(D/'seal.json')
    for n,h in g['files'].items():assert sha(D/n)==h
    m=get(D/(k+'.input.json'))
    ids=set();endpoints={};buckets=defaultdict(Counter)
    for code,r in obs.items():
        i=r['i'];pos=[]
        for end in r['stops']:
            j,=[u for u,p in enumerate(m['offsets'][i])if p==[end,end+1]]
            ids.add(m['ids'][i][j])
            pos.append(m['paths'][i][j])
        assert pos[-1]==m['paths'][i][-1]
        endpoints[code]=pos
        buckets[tuple(m['ids'][i][-24:])][tuple(r['ref'])]+=1
    assert len(ids)==1 and [len(set(s))for s in zip(*endpoints.values())]==[2,4,8]
    assert len(buckets)==4 and sum(max(a.values())for a in buckets.values())==4
    return dict(endpoints=endpoints,word=next(iter(ids)),cap24=4)
def reader(k,obs):
    p=prepare(k,obs)
    ix=p['endpoints']
    results={}
    with np.load(D/(k+'.states.npz'),allow_pickle=False)as f:
        for layer in (0,12):
            h=f['h'+str(layer)]
            runs={}
            for kind in ('last','local'):
                rows={a:{} for a in obs}
                for q,name in enumerate('LP'):
                    # For L, z never enters its answer. For P, y never enters its answer.
                    slot=1+q;other=3-slot
                    for fixed in '01':
                        src=sorted(code for code in obs if code[other]==fixed)
                        tgt=sorted(code for code in obs if code[other]!=fixed)
                        assert len(src)==len(tgt)==4
                        assert [[obs[a]['factors'][j]for a in src]for j in [0,slot]]==[U.tolist(),V.tolist()]
                        assert all(obs[a]['ref'][q]==obs[b]['ref'][q]==v for a,b,v in zip(src,tgt,Y,strict=True))
                        for a in tgt:rows[a][name]={}
                        for field,at,y in [('x',0,U),('pointer',slot,V),('direct',slot,Y)]:
                            loc=2 if kind=='last' else at
                            train=[ix[a][loc]for a in src]
                            test=[ix[a][loc] for a in tgt]
                            seen=len(set(train)&set(test))
                            assert (not seen) if kind=='last' else True
                            fn,res=separator(h[train].astype('f8'),y)
                            v=fn(h[test].astype('f8'))
                            for a,j,s in zip(tgt,test,v,strict=True):
                                rows[a][name][field]=dict(score=s,margin=res['margin'],pred=sign(s) if res['margin']>E else 0,shared=j in train)
                stats=defaultdict(int)
                for a,row in rows.items():
                    xs=[];combo=[];single=[];allok=[]
                    for q,name in enumerate('LP'):
                        rec=row[name];r=obs[a]
                        x,v,d=[rec[key]['pred'] for key in ['x','pointer','direct']]
                        xs.append(x);combo.append(x*v);single.append(d)
                        ok=x==r['factors'][0] and v==r['factors'][q+1]
                        allok.append(ok)
                        for label,hit in [('x',x==r['factors'][0]),('pointer',v==r['factors'][q+1]),('fields',ok),('direct',d==r['ref'][q]),('product',x*v==r['ref'][q])]:
                            stats[name+'_'+label]+=int(hit)
                        for fld in ['x','pointer','direct']:stats[name+'_'+fld+'_seen']+=int(rec[fld]['shared'])
                    stats['consistent']+=int(xs[0]!=0 and xs[0]==xs[1])
                    stats['fields']+=int(all(allok))
                    for key,b in [('product',combo),('direct',single)]:
                        stats[key]+=int(b==r['ref'])
                        stats[key+'_diff']+=int(b==r['ref']and r['ref'][0]!=r['ref'][1])
                        stats[key+'_same_or_diff']+=int(b[0]*b[1]==r['ref'][0]*r['ref'][1])
                if layer==0:assert stats['product']==stats['direct']==stats['fields']==0
                assert stats['fields']<=stats['product'] and stats['fields']<=stats['consistent']
                runs[kind]=dict(rows=rows,stats=dict(stats),passed=stats['fields']==8)
            results[str(layer)]=runs
            del h
    return dict(**p,layers=results)
def run():
    p=get('probe.scores.json')
    obs=index()
    assert len(obs)==8
    out={}
    for k in K:
        if psutil.virtual_memory().available/2**20<340:raise SystemExit('low memory')
        out[k]=dict(A=part_a(k,p),B=reader(k,obs))
        assert psutil.Process().memory_info().peak_wset/2**20<120
    return dict(plan=sha(B/'separate.fix.json'),obs=obs,results=out)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['seal'],['write'],['check'])
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert sha(B/'separate.plan.json')=='13a62a6901961a3cf17589c79b1ae3ef083d97cf7b2a5f67b8fad7201ee6f1e6'
    old=pins()
    old['预织局部网/separate.py']=sha(B/'separate.before.txt')
    assert old==get('separate.plan.json')['pins']
    if sys.argv[1]=='seal':
        assert not (B/'separate.json').exists()
        for k in K:print(k,prepare(k,index())['word'])
        put('separate.fix.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),pins=pins(),prior=sha(B/'separate.plan.json'),
            issue='No output. Local loop f shadowed the open npz after h0, TypeError at line 86 before h12. Rename loop variable only.'))
        print('plan',sha(B/'separate.fix.json'));sys.exit()
    assert get('separate.fix.json')['pins']==pins()
    result=run()
    if sys.argv[1]=='write':put('separate.json',result)
    assert result==get('separate.json')
    for k,n in result['results'].items():
        print(k,'A', {a:v for a,v in n['A'].items()if a!='answers'})
        for key,mode in n['B']['layers']['12'].items():print(k,key,{a:v for a,v in mode['stats'].items()if not a.endswith('seen')})
    print(sha(B/'separate.json'),psutil.Process().memory_info().peak_wset/2**20)
