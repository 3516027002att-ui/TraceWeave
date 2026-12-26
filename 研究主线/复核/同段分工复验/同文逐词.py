"""Replay distance contrasts in the recorded paragraph at the original token coordinates."""
import sys,math
from collections import Counter,defaultdict
from cohort import HERE as H,read,verify
from check_choices import save,reserve,np

def split(a,b,i,j,x,rows,groups,off,score):
    U,V=(dict(t)for t in rows)
    first,second=groups
    left1,right1,left2,right2=map(set,[first[1],first[2],second[1],second[2]])
    assert set(U)==set(first[0]) and set(V)==set(second[0])
    assert left1.isdisjoint(right1) and left2.isdisjoint(right2)
    data=[];keys=defaultdict(list);direct=[]
    for t in sorted(U.keys()|V.keys()):
        w,v=U.get(t,0.),V.get(t,0.)
        comp=float(x[off+t,a]-x[off+t,b])
        contribution=(w-v)*comp
        zone='left'if t in left1 else 'right'if t in right2 else 'between'
        shared=t in U and t in V
        for category in (zone,'shared'if shared else 'distinct','pos'if contribution>0 else 'neg'if contribution<0 else 'zero'):
            keys[category].append(contribution)
        direct.append(w*comp)
        data.append([t,zone,shared,w,v,comp,contribution])
    diff=float(score[i,a]-score[i,b]-score[j,a]+score[j,b])
    err=abs(diff-math.fsum(row[-1]for row in data))
    assert err<1e-9
    firstdiff=float(score[i,a]-score[i,b])
    assert abs(math.fsum(direct)-firstdiff)<1e-9
    if data:
        pos=max(range(len(data)),key=lambda k:abs(direct[k]))
        changed=math.fsum(direct[:pos]+direct[pos+1:])
        assert abs(changed-float(score[j,a]-score[j,b])-(diff-direct[pos]))<1e-9
        test=[data[pos][0],direct[pos],changed]
    else:test=[]
    return dict(cols=[a,b],delta=diff,error=err,subtotals={k:math.fsum(v)for k,v in keys.items()},terms=data,zero_one_weight=test)

def run():
    assert __debug__ and sys.argv[1:]==['--after-seal']
    reserve()
    for name in ['提议齐备','同文距离封存','全体提议封存','原位续接封存']:verify(H/(name+'.json'))
    pack=read(H/'qwenpack.json')
    wt=read(H/'同文距离/weights.json')
    offers=read(H/'全体提议/offers.json')
    plan=read(H/'原位续接/qwen-pool.json')['plan']
    articles=read(H/'逐处复算.json')['articles']
    counts=Counter();idx=0;records={};worst=0
    with np.load(H/'同文距离/distance.npz')as dist:
        for k,doc in pack.items():
            reserve()
            body=wt[k];t0=[0];r0=[0]
            for z in body:
                t0.append(t0[-1]+z['n']);r0.append(r0[-1]+len(z['rows']))
            g0=plan[idx:idx+len(body)]
            assert len(g0)==len(doc['p']) and r0[-1]==len(articles[k]['reader'])
            idx+=len(body)+len(doc['f'])
            rec=[]
            for e in articles[k]['methods']['b_Tqwen12']['pairs']:
                p,i,j,a,b=[e[s]for s in ['p','i','j','a','b']]
                pos=[i-r0[p],j-r0[p]]
                groups=[g0[p][4*m:4*m+4]for m in pos]
                tag=dict(p=p,i=i,j=j,a=a,b=b,first=e['first'])
                tag['same_positions']={}
                for z,w in enumerate('blra'):
                    if groups[0][z]==groups[1][z]:
                        counts['same_'+w]+=1
                        for label in ('qwen12','T','Tqwen12'):
                            cmp=articles[k]['methods'][w+'_'+label]['pairs'][len(rec)]
                            assert (cmp['i'],cmp['j'])==(i,j)
                            tag['same_positions'][w+'_'+label]=cmp['verdict']
                            counts['same_'+w+'_'+label+'_nonzero']+=int(cmp['verdict']!=0)
                        assert tag['same_positions'][w+'_qwen12']==0
                rec.append(tag)
            for l in [0,12]:
                dots=dist[k+'_H_'+str(l)]
                for w in 'uw':
                    score=dist[k+'_'+w+'_'+str(l)];method=w+'_qwen'+str(l)
                    lookup={(g,i,j):(a,b)for g,i,j,a,b in offers[k][method]}
                    for row in rec:
                        if not row['first']:continue
                        p,i,j,a,b=[row[s]for s in ['p','i','j','a','b']]
                        pos=[i-r0[p],j-r0[p]]
                        groups=[g0[p][4*m:4*m+4]for m in pos]
                        weights=[body[p]['rows'][m][w]for m in pos]
                        option=lookup[p,i,j]
                        counts[method+'_ordered']+=int(option==(a,b))
                        counts[method+'_unordered']+=int(set(option)=={a,b})
                        results={}
                        for role,cols in [('offered',option),('actual',(a,b))]:
                            z=split(*cols,i,j,dots,weights,groups,t0[p],score)
                            results[role]=z
                            worst=max(worst,z['error']);counts['decompositions']+=1
                        row[method]=results
            counts.update(primary=len(rec),first=sum(r['first']for r in rec))
            records[k]=rec
    assert idx==len(plan)and counts['primary']==271 and counts['decompositions']==8*counts['first']
    print(dict(counts),worst)
    save('逐词分差',dict(terms=['position','zone','shared','wi','wj','h_dot_difference','contribution'],
        counts=dict(counts),max_error=worst,records=records))
if __name__=='__main__':run()
