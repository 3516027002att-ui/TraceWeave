"""Aggregate only after independent verification. Report denominators, ambiguous anchors & missed proposals."""
from audit_slots import *
from statistics import mean
def vector(values):
    return dict(positive=values.count(1),unclear=values.count(0),negative=values.count(-1))
def aggregate(items):
    doc=defaultdict(list);para=defaultdict(list)
    for name,p,v in items:
        doc[name].append((v+1)/2);para[name,p].append((v+1)/2)
    return dict(**vector([v for k,p,v in items]),pairs=len(items),paragraphs=len(para),documents=len(doc),
             by_doc=mean(mean(t)for t in doc.values())if doc else None,
             by_para=mean(mean(t)for t in para.values())if para else None)
def main():
    G={'开发':DEV,'保留':TEST,'五篇':[d for d in TEST if d not in ['h5','i7','t5']]}
    G.update({d:[d]for d in ALL})
    key=read('answers.json');raw=read('逐处计分/judge.json');drops=read('局部与其余各处.json')
    proof=read('短引对照/proof.json');refs=read('原件逐处.json');info=read('地址.json')
    ext={};sites={};choices={}
    with np.load('相同输入/fixed.npz')as ds:
        for d in ALL:
            z=key[d]['slots'];a=[r['j']for r in z]
            pred=[t['f']for t in proof[d]]
            scores={m:ds[d+'_'+m].argmax(1).tolist()for m in MAIN}
            scores['reader']=pred
            sites[d]=[dict(i=i,p=s['p'],target=a[i],truth=info[d]['labels'][i]['label'],risk=s['risk'],
                     main={m:x[i]for m,x in scores.items()},strict=proof[d][i]['strict'])for i,s in enumerate(z)]
            choices[d]=[]
            for idx,(i,j,_,__,main,kind)in enumerate(raw[d]['b_T']['swaps']):
                choices[d].append(dict(p=z[i]['p'],i=i,j=j,targets=[a[i],a[j]],main=main,sametype=kind,
                    gap={m:raw[d][m]['swaps'][idx][2]for m in MAIN},
                    ends={m:[bool(pr[t]==a[t])for t in [i,j]]for m,pr in scores.items()}))
            for k,i in [('T0','b_Tqwen0'),('T12','b_Tqwen12')]:
                for r in sites[d]:
                    r[k]=int(r['main'][i]==r['target'])-int(r['main']['b_T']==r['target'])
            ext[d]={}
            for m in ['reader','original_order']:
                if m=='reader':
                    ranks=[1 if a[i]==j else 0 for i,j in enumerate(pred)]
                    swaps=[];asy=[]
                else:
                    ranks=[];swaps=[];asy=[]
                for i,j,_,__,main,kind in raw[d]['b_T']['swaps']:
                    if m=='reader':v=int(pred[i]==a[i])+int(pred[j]==a[j])-int(pred[i]==a[j])-int(pred[j]==a[i])
                    else:v=info[d]['order'][a[j]]-info[d]['order'][a[i]]
                    swaps.append([i,j,0,verdict(v),main,kind])
                for p,ii in plan(z).items():
                    targets=[a[i]for i in ii]
                    if len(set(targets))<2:continue
                    if m=='reader':v=int([pred[i]for i in ii]==targets)
                    else:v=int(sorted(targets,key=lambda t:info[d]['order'][t])==targets)
                    asy.append(dict(p=p,verdict=v,sites=ii))
                ext[d][m]=dict(ranks=ranks,swaps=swaps,assignments=asy)
    save('各处预测.json',sites);save('三法逐对.json',choices)
    report={}
    for g,docs in G.items():
        report[g]={}
        for m in list(raw[ALL[0]])+['reader','original_order']:
            for risk in [True,False]:
                ranks=[];segments=[];valid=[];multi=[];q=defaultdict(list);n_assigned=0
                for d in docs:
                    r=ext[d][m]if m in ext[d]else raw[d][m]
                    z=key[d]['slots']
                    if m!='original_order':
                        for p,ii in plan(z).items():
                            if not risk and z[ii[0]]['risk']:continue
                            rr=[r['ranks'][i]for i in ii]
                            ranks+=rr;segments.append(int(all(u==1 for u in rr)))
                            if len(set(z[i]['j']for i in ii))>=2:multi.append(segments[-1])
                            valid.extend(int(u==1 and proof[d][i]['strict'])for u,i in zip(rr,ii))
                    used=set()
                    for i,j,delta,v,main,kind in r['swaps']:
                        p=z[i]['p']
                        if not risk and z[i]['risk']:continue
                        row=d,p,v
                        q['all'].append(row)
                        if kind:q['same'].append(row)
                        if p not in used:q['first'].append(row)
                        if main:
                            q['primary'].append(row)
                            if kind:q['primary_same'].append(row)
                            if not any(w[:2]==(d,p)for w in q['primary_first']):q['primary_first'].append(row)
                        used.add(p)
                        if m!='original_order':
                            both=all(r['ranks'][l]==1 for l in (i,j))
                            q['both'].append((d,p,1 if both else -1))
                            if main:q['primary_both'].append((d,p,1 if both else -1))
                    for o in r['assignments']:
                        if risk or not z[o['sites'][0]]['risk']:
                            q['segment'].append((d,o['p'],o['verdict']));n_assigned+=1
                readable=m not in ('reader','original_order')
                s=dict(n=len(ranks),one=ranks.count(1),three=sum(t<=3 for t in ranks)if readable else None,
                       mrr=mean(1/t for t in ranks)if readable and ranks else None,nsegments=len(segments),whole=sum(segments),
                       n_multi=len(multi),whole_multi=sum(multi),
                       strict=sum(valid)if m=='reader'else None,
                       swaps={t:aggregate(q[t])for t in ('all','primary','primary_same','first','primary_first','same','segment','both','primary_both')})
                if m in MAIN:
                    s['leave']=dict(Counter(t['pattern']for t in drops if t['doc']in docs and t['method']==m and (risk or not key[t['doc']]['slots'][t['i']]['risk'])))
                report[g][m+(''if risk else '_clean')]=s
        if g in ('开发','保留','五篇'):
            for m in MAIN+['reader','original_order']:
                s=report[g][m];p=s['swaps']['primary']
                print(g,m,s['n'],s['one'],s['three'],s['whole'],s['nsegments'],s['whole_multi'],s['n_multi'],p['positive'],p['unclear'],p['negative'],p['by_doc'],s['swaps']['primary_both']['positive'])
    save('分组全表.json',report)
if __name__=='__main__':main()
