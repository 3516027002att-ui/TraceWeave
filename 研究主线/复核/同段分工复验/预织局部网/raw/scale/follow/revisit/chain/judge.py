"""Post-seal scoring. Keep reading, comparison, assignment, and reuse separate."""
from blind import *
from collections import defaultdict,Counter
from decimal import Decimal
from itertools import combinations,product
def one(z,b=1):
    order=sorted(z,key=lambda k:(-z[k],k))
    if b>len(order) or b==0:return []
    if b<len(order) and abs(z[order[b-1]]-z[order[b]])<=1e-12:return []
    return sorted(order[:b])
def run_doc(data,ref):
    proposed=data['rows']
    by={tuple(v['span']):k for k,v in ref['rows'].items()}
    label={i:by.get(tuple(v['line']))for i,v in enumerate(proposed)}
    assert set(label.values())==set(ref['rows'])and len(label)==len(by)
    for i,r in enumerate(proposed):
        t=ref['rows'][label[i]]
        assert t['printed'][2]==r['num'] and r['path']==t['printed'][1]and r['code']==t['h'] and t['beta']==r['value']
    groups=defaultdict(list)
    for i,r in enumerate(proposed):
        if r['group']:groups[(r['table'],r['code'],tuple(r['pieces']))].append(i)
    pairs={k[1]:w for k,w in groups.items() if len(w)==2 and proposed[w[0]]['group']!=proposed[w[1]]['group']}
    assert len(pairs)==len(groups)
    assert all([label[i]for i in w]==['low/'+h,'above/'+h]for h,w in pairs.items())
    markers={tuple(v['anchor']):v for v in data['marks']}
    stats=Counter();cases=[];summaries={}
    for j,t in enumerate(ref['tests']):
        a=markers.get(tuple(t['anchor']));opts=t['admissible']
        budget=len(opts[0]);assert all(len(v)==budget for v in opts)
        if not a:
            cases.append(dict(j=j,miss=True));continue
        assert a['sentence']==t['sentence'] and a['kind']=='compare'
        item=dict(j=j,p=t['p'],anchor=t['anchor'],sentence=t['sentence'],word=a['raw'],prob=a['prob'],opts=opts,phases={})
        for phase,u in a['read'].items():
            assert u['aligned'] and len(u['scores'])==len(proposed)
            sc=dict(u['scores'])
            result={}
            for name in sc[0]:
                vals={i:r[name] for i,r in sc.items()}
                means={h:sum(vals[i]for i in w)/len(w)for h,w in pairs.items()}
                top=one(means);free=one(vals,2)
                topn=one(means,budget)
                rown=one(vals,2*budget)
                # A direct row hit can exist even if the blind grouping lost an address.
                compatible=[sorted(g+'/'+h for h in v for g in ('low','above'))for v in opts]
                hit=(top in opts);hitn=topn in opts
                direct=sorted(label[i]for i in free)in compatible
                directn=sorted(label[i]for i in rown)in compatible
                pred=dict(one=top,free=[label[i]for i in free],allocated=topn,free_allocated=[label[i]for i in rown],
                          unavailable=sorted({h for v in opts for h in v if h not in pairs}),
                          hit=hit,hit_n=hitn,free_hit=direct,free_hit_n=directn)
                result[name]=pred
                if j:
                    out=summaries.setdefault(phase,{}).setdefault(name,Counter())
                    out.update(dict(n=1,one_pair=hit,one_free=direct,given_pairs=hitn,given_rows=directn,abstain=not top))
            item['phases'][phase]=dict(t=u['t'],result=result)
        cases.append(item)
    for ph in summaries:
        for key in summaries[ph]:
            def ok(j):return not cases[j].get('miss')and cases[j]['phases'][ph]['result'][key]['hit_n']
            def together(j,k):
                s,t=cases[j],cases[k]
                assert t['sentence']==s['sentence']
                a=s['phases'][ph];b=t['phases'][ph]
                if ph=='sentence':assert a['t']==b['t'] and a['result'][key]['one']==b['result'][key]['one']
                return ok(j)and ok(k)
            summaries[ph][key]['same_sentence_set']=[together(1,2),together(4,5)]
    bridge=tuple(ref['reuse'][1][:1]+[ref['reuse'][1][0]+5])
    assert bridge in markers and markers[bridge]['kind']=='bridge'
    return dict(untested=[a['anchor']for k,a in markers.items()if list(k)not in [t['anchor']for t in ref['tests']]and k!=bridge],
                counts=dict(Counter(m['kind']for m in data['marks'])),bridge=bridge,groups=pairs,labels=label,cases=cases,
                group_missing=sorted({v['h']for v in ref['rows'].values()}-set(pairs)),
                summary=summaries)
def invariants(ref):
    rows=ref['rows']
    data={h:{k:Decimal(rows[k+'/'+h]['beta'])for k in ('low','above')}for h in sorted(set(t['h']for t in rows.values()))}
    same={h:rows['low/'+h]['verdict']==rows['above/'+h]['verdict']for h in data}
    def signatures(d):
        dif={h:v['low']-v['above']for h,v in d.items()}
        return {h:str(x)for h,x in dif.items()},{h:(x<0)for h,x in dif.items()}
    base,direction=signatures(data)
    result=[];valid=[]
    for i,pattern in enumerate(product([0,1],repeat=len(data))):
        swapped=[h for h,v in zip(data,pattern,strict=True)if v]
        target={h:({k:v['low'if k=='above'else 'above']for k in v} if h in swapped else v)for h,v in data.items()}
        assert all(same.values())
        new,sign=signatures(target)
        assert sorted(v for z in target.values()for v in z.values())==sorted(v for z in data.values()for v in z.values())
        assert set(swapped)=={h for h in data if direction[h]!=sign[h]}
        possible=[]
        for t in ref['tests'][1:]:
            possible.append([o for o in t['admissible']if all(sign[h]for h in o)])
        if all(possible):valid.append(swapped)
        result.append(dict(swapped=swapped,fit=possible))
    assert len(result)==128
    return dict(differences=base,patterns=result,all_consistent=valid)
def main(write):
    go()
    ref=read(J/'private.json')
    result={}
    for m in models:
        path=J/'proposals'/m
        f=path/read(path/'seal.json')['tag']/'scores.json'
        result[m]=run_doc(read(f),ref)
        print(m,result[m]['counts'],len(result[m]['untested']))
        for ph,x in result[m]['summary'].items():
            print(ph,','.join(k+'='+str(v['one_pair'])+'/'+str(v['given_pairs'])+'/'+str(v['given_rows'])for k,v in x.items()))
    f=J/'judged.json';out=dict(blind=sha(J/'blind.json'),judge=sha(Path(__file__)),models=result,swap=invariants(ref))
    if write:put(f,out)
    assert read(f)==json.loads(json.dumps(out))
    print(sha(f),out['swap']['differences'],len(out['swap']['all_consistent']))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    main(sys.argv[1]=='write')
