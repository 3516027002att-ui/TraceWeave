"""After closing the readouts, compare with the independent equation and table key."""
from itertools import combinations
from common import read,sha,B,put,MODELS,pins
from grade import tally,labels,seal
import sys,math
EPS=1e-8
def squares(key):
    ids={(v['order'],*v['cols'][::1 if v['order']=='PC' else -1],v['target']):i for i,v in key.items()}
    assert len(ids)==36
    result={}
    for order in ('PC','CP'):
        for a,b in combinations(range(1,4),2):
            rows=[ids[order,i,j,t] for i,j in [(a,b),(b,a)]for t in 'PC']
            assert [key[n]['correct'] for n in rows]==[a,b,b,a]
            result[order+str(a)+str(b)]=(a,b,rows)
    assert sorted(n for a,b,l in result.values()for n in l)==sorted(i for i,v in key.items() if len(set(v['cols']))==2)
    return result
def assess(key,scores):
    t=tally(key,scores,False)
    rect={}
    for code,(a,b,ids) in squares(key).items():
        g=[scores[i][a-1]-scores[i][b-1] for i in ids]
        margins=[u*v for u,v in zip([1,-1,-1,1],g,strict=True)]
        ok=[t['items'][i][2]=='ok' for i in ids]
        delta=math.fsum(margins)/4
        assert not all(ok) or min(margins)>EPS-1e-12
        rect[code]=dict(ids=ids,gaps=g,delta=delta,positive=delta>EPS,strict2=min(margins)>EPS,
            strict3=all(ok),both=sum([all(ok[:2]),all(ok[2:])]))
    octets={}
    for pair in ('12','13','23'):
        p,c=[rect[o+pair]for o in ('PC','CP')]
        delta=(p['delta']+c['delta'])/2
        signs=[]
        for q in (p,c):
            for i,g in zip(q['ids'],q['gaps'],strict=True):
                r=key[i]
                signs.append((1 if r['order']=='PC'else -1)*(1 if r['cols'][0]<r['cols'][1]else -1)*(1 if r['target']=='P'else -1)*g)
        assert abs(delta-math.fsum(signs)/8)<1e-12
        octets[pair]=dict(delta=delta,positive=delta>EPS,both_positive=p['positive']and c['positive'],strict3=p['strict3']and c['strict3'])
    return dict(main=t['unequal'],same=t['equal'],counts=t['counts'],items=t['items'],octets=octets,
                **{tag:sum(z[tag] for z in rect.values()) for tag in ['positive','strict2','strict3','both']},rect=rect)
def selftest():
    key=labels()
    def test(fun):
        return assess(key,{i:fun(v) for i,v in key.items()})
    perfect=test(lambda r:[int(c==r['correct']) for c in [1,2,3]])
    first=test(lambda r:[int(c==r['cols'][0]) for c in [1,2,3]])
    both=test(lambda r:[r['cols'].count(c) for c in [1,2,3]])
    miss=test(lambda r:[int(c==r['correct'] and len(set(r['cols']))==2) for c in [1,2,3]])
    # Additive dependence on both the entire prefix and ending yields zero interaction.
    add=test(lambda r:[int(r['cols'][1]==c)+int(r['target']=='C' and c==2) for c in [1,2,3]])
    assert perfect['main']==miss['main']==24 and perfect['strict3']==miss['strict3']==6
    assert perfect['both']==12 and perfect['same']==12 and miss['same']==0
    assert first['main']==12 and both['main']==0 and both['same']==12
    assert all(r['positive']==r['both']==0 for r in [add,first,both])
    assert all(q['delta']==0 for q in add['rect'].values())
    # Positive two-way response can be overwhelmed by the unused number.
    third=test(lambda r:[2*int(c not in r['cols'])+int(c==r['correct']) for c in [1,2,3]])
    assert third['positive']==third['strict2']==6 and not third['strict3'] and not third['main']
    print('PASS 6 hand controls, 6 rectangles')
def direct(k,key,obj):
    import numpy as np
    meta=read(B/(k+'.input.json'))
    ends=[s[-1][-1] for s in meta['slots']]
    cal={i:[]for i in (1,2,3)}
    for i,s in enumerate(read(B/'passages.json')):
        if str(i) in key:continue
        n=int(s['text'].split('(')[1][0])
        cal[n].append(i)
    assert all(len(v)==2 for v in cal.values())
    max_error=0
    with np.load(B/(k+'.states.npz'),allow_pickle=False) as st:
        assert all(st['q'+str(l)].shape[-1]==obj['head_dim'] for l in (4,8,12))
        words=[]
        for i,r in enumerate(read(B/'passages.json')):
            tag=r['text'].rindex('workers')+len('workers')
            pos,=[j for j,(l,r) in enumerate(meta['offsets'][i]) if l<tag==r]
            words.append(meta['paths'][i][pos])
        assert words==obj['word_addrs']
        for depth,prefix,idx in [(0,'0',ends),(12,'12',ends),(0,'0w',words),(12,'12w',words)]:
            x=st['h'+str(depth)][idx].astype('f8')
            u=x/np.sqrt(np.einsum('ij,ij->i',x,x))[:,None]
            p={i:u[v].mean(axis=0) for i,v in cal.items()}
            for name,data in [('raw',x),('unit',u)]:
                scores=obj['readouts'][prefix+name]['shared']
                for a,b,ids in squares(key).values():
                    y,z,w,h=data[list(map(int,ids))]
                    direct=(((y-z)-(w-h))/4)@(p[a]-p[b])
                    calc=math.fsum(s*(scores[i][a-1]-scores[i][b-1])for s,i in zip([1,-1,-1,1],ids))/4
                    max_error=max(max_error,abs(float(direct)-calc))
    assert max_error<1e-10
    return max_error
def calculate(states):
    assert read(B/'key.json')==seal()
    plan=read(B/'common.plan.json')
    assert plan['files']==pins() and plan['score']==sha(B/'common_score.py')
    dst=B/'common.proposals.json'
    assert read(B/'common.proposals.lock.json')==dict(plan=sha(B/'common.plan.json'),output=sha(dst))
    key=labels()
    source=read(dst)
    assert set(source)==set(MODELS)
    rec={}
    for k in MODELS:
        o=source[k]
        assert o['guard']==sha(B/(k+'.guard.json'))
        base=read(B/(k+'.proposals.json'))
        assert read(B/(k+'.proposals.lock.json'))['score']==sha(B/(k+'.proposals.json'))
        assert o['head_dim']==dict(qwen=256,dec=256,bloom=64,smol=64)[k]
        outcome={}
        for layer,group in o['readouts'].items():
            tmp={m:assess(key,a) for m,a in group.items()}
            if layer=='12unit':
                m=base['columns']['h12_w1_cal']
                assert max(abs(a-b)for i,q in m.items()for a,b in zip(group['own'][i],q,strict=True))<1e-12
                assert tmp['own']==assess(key,m)
            if layer.startswith('0'):
                assert all(not v['main']and not v['same']for v in tmp.values())
            outcome[layer]=tmp
        scale={}
        for name,mat in base['positions'].items():
            as_written={i:[x/math.sqrt(o['head_dim']) for x in z]for i,z in mat.items()}
            t,u=tally(key,mat,True),tally(key,as_written,True)
            scale[name]=dict(changes=[i for i in key if t['items'][i]!=u['items'][i]],orig=t['counts'],literal=u['counts'])
        rec[k]=dict(outcome=outcome,scale=scale)
        if states:print(k,'direct',direct(k,key,o))
    return dict(lock=sha(B/'common.proposals.lock.json'),key=sha(B/'key.json'),results=rec)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['self'],['write'],['check'],['states'])
    selftest()
    if sys.argv[1]!='self':
        data=calculate(sys.argv[1]!='check')
        if sys.argv[1]=='write':put(B/'common.results.json',data)
        assert read(B/'common.results.json')==data
        for k,v in data['results'].items():
            print(k,'d vs sqrt',sum(len(a['changes']) for a in v['scale'].values()))
            for p in ['12unit','12raw','12wunit','12wraw']:
                for mode,row in v['outcome'][p].items():
                    if mode=='shared' or p=='12unit':
                        print(p,mode,*(row[t]for t in ('main','same','both','positive','strict2','strict3')),
                            [round(r['delta'],10) for r in row['octets'].values()])
