"""Finite versions, token witnesses and a cross-context linear test on existing cache only."""
from transfer import K,B,get,put,sha,indices,pins
import sys,time,itertools,math,re,psutil
import numpy as np
E=1e-6
U=np.array([1,1,-1,-1],dtype='f8')
V=np.array([1,-1,1,-1],dtype='f8')
Y=U*V
def foot():
    return dict(files={q:sha(B/q) for q in ('probe.md','probe.py','probe_score.py','transfer.py','passages.json','seal.json',
                   *[k+'.guard.json'for k in K])})
def norm(x):return float(np.linalg.norm(x))
def dist(x,a,b):
    d=b-a
    return a if not np.any(d) else a+np.clip((x-a)@d/(d@d),0,1)*d
def project(r,b,c):
    # Candidate projection onto the span or one of the four line segments.
    mat=np.stack([b,c],axis=1)
    coef=np.linalg.lstsq(mat,r,rcond=None)[0]
    z=[dist(r,s*b,t*c)for s,t in itertools.product((1,-1),repeat=2)]
    if np.abs(coef).sum()<=1:z.append(mat@coef)
    return min(z,key=lambda v:norm(r-v))
def gap(x,y):
    p,q=x[y>0]
    u,v=x[y<0]
    choices=[norm(t-dist(t,p,q))for t in [u,v]]+[norm(t-dist(t,u,v))for t in [p,q]]
    mat=np.stack([q-p,u-v],axis=1)
    a=np.linalg.lstsq(mat,u-p,rcond=None)[0]
    if np.min(a)>=0 and np.max(a)<=1:choices.append(norm(p-u+mat@a))
    return min(choices)/2
def separator(x,y=Y):
    assert x.shape[0]==4 and y.sum()==0
    a=x.mean(0);radius=max(norm(z-a) for z in x)
    scale=radius if radius else 1.
    z=(x-a)/scale
    b,c,r=[t@z/4 for t in (U if np.array_equal(y,Y)else Y,V if np.array_equal(y,U)or np.array_equal(y,Y)else U,y)]
    # Alternative basis for the two one-factor controls.
    assert np.allclose(z,np.outer(y,r)+np.outer(U if np.array_equal(y,Y)else Y,b)+np.outer(V if not np.array_equal(y,V)else U,c),atol=1e-12,rtol=0)
    closest=project(r,b,c)
    raw=r-closest
    m=norm(raw)
    independent=gap(z,y)
    assert abs(independent-m)<1e-10
    w=raw/m if m>1e-12 else np.zeros_like(r)
    h=(abs(w@(b+c))-abs(w@(b-c)))/2
    def values(t):
        return (((t-a)/scale)@w+h).tolist()
    assert abs(min(np.array(values(x))*y)-m)<1e-10
    return values,dict(margin=m,interaction=norm(r),error=abs(m-independent),radius=radius)
def support(seq):
    # Only positions with nonconstant IDs can occur in a minimal set.
    assert len(seq)==4 and len({len(row)for row in seq})==1
    changing=[j for j,q in enumerate(zip(*seq))if len(set(q))>1]
    assert len(changing)<=4
    out=[]
    for i,row in enumerate(seq):
        minimal=[]
        for size in range(len(changing)+1):
            for s in itertools.combinations(changing,size):
                if any(set(a)<=set(s)for a in minimal):continue
                if all(Y[l]==Y[i] or any(t[j]!=row[j]for j in s)for l,t in enumerate(seq)):
                    minimal.append(list(s))
        out.append(minimal)
    assert out[1:]==[out[0]]*3
    return out[0]
def maprows(k):
    g=get(k+'.guard.json')
    assert g['status']=='ok' and g['seal']==sha(B/'seal.json')
    for n,h in g['files'].items():assert sha(B/n)==h
    groups,texts=indices()
    data=get('passages.json');meta=get(k+'.input.json')
    groups4={};probes={};token={}
    for o,group in enumerate(groups):
        for i in group:
            q=texts[i]
            s=data[i]['text']
            if not re.search('practice|confidence',q,re.I):continue
            tag=('P' if 'practice'in q else 'C')+str(o)
            coords=[s[a:b].strip() for a,b in meta['offsets'][i][-len(meta['slots'][i][-1]):]]
            after=[j for j,x in enumerate(coords)if x=='workers']
            if not after:continue
            path=meta['slots'][i][-1]
            ids=meta['ids'][i][-len(path):]
            if q.startswith('For ')and 'report the slope for'in q:
                assert len(after)==2 and coords[-1]=='.'
                first,second=after
                assert coords[first-3]=='for'and coords[first-2] in ['higher','lower']
                u=1 if coords[first-2]=='higher'else -1
                v=1 if q.split(', ')[1].startswith('report ')else -1
                ends=dict(before=first-3,first=first,second=second,last=len(coords)-1)
                rec=groups4.setdefault(tag,{})
                assert (u,v)not in rec
                rec[u,v]=(i,ids,path,ends,coords)
            elif not q.startswith('For ') and len(set(re.findall(r'(higher|lower) caste',q)))==1:
                probes.setdefault(tag,[]).append([i,path[after[0]],ids[after[0]]])
    assert len(groups4)==len(probes)==4
    ids0=set();out={}
    for tag,m in groups4.items():
        data4=[m[t]for t in zip(U,V)]
        idx,seq,paths,positions,words=list(map(list,zip(*data4)))
        assert len(seq)==4 and all(r==positions[0]for r in positions)
        assert len(probes[tag])==4
        ids0.update(z[2]for z in probes[tag])
        windows={}
        for name,t in positions[0].items():
            assert len({s[t]for s in seq})==1
            if name in ('first','second'):ids0.add(seq[0][t])
            witnesses=support([s[:t+1]for s in seq])
            assert len(witnesses)==dict(before=0,first=1,second=4,last=4)[name]
            assert all(len(a)==2 for a in witnesses)
            changes=sorted(set(j for a in witnesses for j in a))
            windows[name]=dict(local=t,ids=[p[t]for p in paths],support=witnesses,
                        cues={str(j):[w[j]for w in words]for j in changes})
        assert all(seq[0][j]==seq[1][j] and seq[2][j]==seq[3][j] or seq[0][j]==seq[2][j] and seq[1][j]==seq[3][j]for j in range(len(seq[0])))
        assert sorted(seq[0])==sorted(seq[2]) and sorted(seq[1])==sorted(seq[3])
        assert windows['before']['ids'][0]==windows['before']['ids'][2] and windows['before']['ids'][1]==windows['before']['ids'][3]
        out[tag]=dict(rows=idx,windows=windows,real=probes[tag])
    assert len(ids0)==1
    return out
def one(k):
    src=maprows(k)
    results={}
    with np.load(B/(k+'.states.npz'),allow_pickle=False)as f:
        for layer in (0,4,8,12):
            h=f['h'+str(layer)]
            for name in ('before','first','second','last'):
                res={}
                def xn(t):
                    return h[src[t]['windows'][name]['ids']].astype('f8')
                for tag,p in src.items():
                    x=xn(tag)
                    article='C' if tag[0]=='P'else 'P'
                    o=str(1-int(tag[1]))
                    pairs=dict(self=tag,topic=article+tag[1],order=tag[0]+o,both=article+o)
                    rows={}
                    for title,y in [('ask',Y),('group',U),('verb',V)]:
                        fn,info=separator(x,y)
                        outputs={mode:fn(xn(other))for mode,other in pairs.items()}
                        if title=='ask' and name=='first':
                            outputs['reports']={str(i):fn(h[node].astype('f8'))for i,node,_ in src[pairs['both']]['real']}
                        if layer==0 or name=='before' and title!='verb':assert info['margin']<1e-12
                        rows[title]=dict(**info,scores=outputs)
                    res[tag]=rows
                results[name+str(layer)]=res
            del h
    return dict(source=src,values=results)
def selftest():
    # Nonzero interaction insufficient. Orthogonal relation and main effects separate exactly.
    x=(2*U+Y)[:,None]
    fn,stats=separator(x)
    assert stats['interaction']>0 and stats['margin']<1e-12
    for y in [U,V,Y]:
        fn,stats=separator(np.stack([U,V,Y],axis=1),y)
        assert math.isclose(stats['margin'],1/math.sqrt(3))
    x=np.eye(4)
    assert math.isclose(separator(x)[1]['margin'],1/math.sqrt(3))
    print('PASS analytic controls')
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['seal'],['write'],['check'])
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    selftest()
    plan='probe.plan.json'
    if sys.argv[1]=='seal':
        assert not (B/'probe.scores.json').exists()
        for k in K:
            m=maprows(k)
            print(k,[(t,{s:q['support']for s,q in p['windows'].items()})for t,p in m.items()if t.endswith('0')])
        put(plan,dict(utc=time.strftime('%FT%TZ',time.gmtime()),code=foot()))
        print(sha(B/plan))
    else:
        assert get(plan)['code']==foot()
        results={}
        for k in K:
            if psutil.virtual_memory().available/2**20<355:raise SystemExit('memory')
            results[k]=one(k)
            assert psutil.Process().memory_info().peak_wset/2**20<155
        if sys.argv[1]=='write':
            put('probe.scores.json',results)
            put('probe.lock.json',dict(output=sha(B/'probe.scores.json'),plan=sha(B/plan),utc=time.strftime('%FT%TZ',time.gmtime())))
        assert results==get('probe.scores.json') and get('probe.lock.json')['output']==sha(B/'probe.scores.json')
        assert get('probe.lock.json')['plan']==sha(B/plan)
        print('scores',sha(B/'probe.scores.json'))
