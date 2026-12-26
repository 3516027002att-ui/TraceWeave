"""After the proposals agree, reconstruct the publication addresses and count literal matches.
The unit is the marker, except for the separately reported pair diagnostics and macro rates.
"""
import csv,sys
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations
from lxml import etree as ET
from invert import D,sha,sealed,read,write,lock,out,compare,inp,inventory,tokens
P=D.parent
F=P/'漏名'
record=D/'scores.json'
schemes=[x+y for x in 'NFBP' for y in 'UAR']
outcomes=['ok','wrong','tie_in','tie_out','empty']
def addresses(guess):
    p=P/'三套段号.tsv'
    assert sha(p)=='d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141'
    with p.open(encoding='utf-8-sig')as f:gold=list(csv.DictReader(f,delimiter='\t'))
    assert len(gold)==637
    xml=read(P/'原件范围.json')
    obj=read(P/'原件逐处.json')
    offset=0
    rows=[];pairs=[];visible_changes=[]
    for key,(paragraphs,tables),pred in zip(read(P/'原位续接/pack.json'),read(inp),guess,strict=True):
        file=P/xml[key]['path']
        assert sha(file)==xml[key]['sha']
        root=ET.parse(str(file),ET.XMLParser(load_dtd=False,resolve_entities=False,no_network=True))
        body=root.xpath('//body//p')
        slots=[a['id']for a in obj[key]['objects']]
        assert len(slots)==len(set(slots))
        for rid,table in zip(slots,tables,strict=True):
            e,=root.xpath('//body//*[@id=$rid]',rid=rid)
            assert (e.tag=='table-wrap')==bool(table)
            assert table==[[' '.join(c.xpath('string(.)').split())for c in r.xpath('th|td')]for r in e.xpath('.//tr')]
        inv=inventory(tables)
        for pi,(text,targets,(dec,variants))in enumerate(zip(paragraphs,obj[key]['paragraphs'],pred,strict=True)):
            if text!=targets['visible']:
                visible_changes.extend([[key,pi,i,a,b]for i,(a,b)in enumerate(zip(text,targets['visible'],strict=True))if a!=b])
            pidx=int(gold[offset]['body_p'])
            para=body[pidx]
            assert ' '.join(para.xpath('string(.)').split())==' '.join(targets['text'].split())
            refs=para.xpath('.//xref[@ref-type="fig" or @ref-type="table"]')
            mixed=len({r.get('rid') for r in refs})>=2
            for mi,(ref,v)in enumerate(zip(refs,variants,strict=True)):
                label=gold[offset];rid=ref.get('rid');col=slots.index(rid)
                assert (int(label['global']),label['doc'],int(label['p']),int(label['body_p']),int(label['m']),label['rid'],int(label['col']))==(offset,key,pi,pidx,mi,rid,col)
                assert bool(tables[col])==(ref.get('ref-type')=='table')
                assert ' '.join(ref.xpath('string(.)').split())==label['label']
                entry=dict(ix=offset,doc=key,p=pi,body=pidx,marker=mi,col=col,table=bool(tables[col]),mixed=mixed,multi=len(refs)>1,risk=label['risk']!='0')
                flags={}
                for pre,(inds,u,a,r)in zip('NFBP',v,strict=True):
                    for name,val in zip('UAR',(u,a,r)):
                        flags[pre+name]=('empty'if not val else 'ok'if val==[col] else 'wrong'if len(val)==1 else 'tie_in'if col in val else 'tie_out')
                values=sorted({dec[j][2]for j in v[0][0]})
                rows.append(dict(**entry,result=flags,N=values,pred={k:vals[i+1]for vals,letter in zip(v,'NFBP')for i,k in enumerate(letter+s for s in 'UAR')}))
                for x,y in combinations(values,2):
                    rr,pp=inv
                    if min(len(pp[x]),len(pp[y]))<2:continue
                    common=sorted(pp[x]&pp[y])
                    same=sorted({i for i,_ in rr[x]&rr[y]})
                    pairs.append(dict(ix=offset,x=x,y=y,A=common,R=same,truth=col))
                offset+=1
    assert visible_changes==[['t16',6,i,a,b]for i,a,b in [(329,'〈','〈'),(332,'〉','〉'),(336,'〈','〈'),(339,'〉','〉')]]
    assert offset==637 and [r['ix']for r in rows if r['risk']]==[477,478]
    return rows,pairs
def figures(rows):
    ret={}
    for key in schemes:
        c=Counter(z['result'][key]for z in rows)
        groups=defaultdict(list)
        for r in rows:groups[r['doc']].append(r['result'][key])
        rate=sum(Fraction(v.count('ok'),len(v))for v in groups.values())/len(groups)
        ret[key]=[*(c[out]for out in outcomes),str(rate),len(groups)]
    return ret
def test_again(rows):
    assert sha(F/'audited.json')=='a34ccb99dcfd937e571ca1cc84bc7924c9db3e1dc66226765abb45d6db835e15'
    assert sha(F/'checksets.json')=='c52068699f540fdfa55c623a606e412fc183d1a552186f48638569235538ad5b'
    audit=read(F/'audited.json')['full']
    filt=read(F/'checksets.json')
    info=read(F/'anon.json')
    leaks={}
    for method,j in [('T1',0),('H1',4)]:
        corrupt={};ix=0
        for (n,gs,lists),results in zip(info,filt,strict=True):
            corrupt[ix]=(gs,results[j][2])
            ix+=len(gs)
        samples=[]
        for ids,*_ in audit[method]['1']['leaks']:
            gs,x=corrupt[ids[0]]
            for i,h in zip(ids,gs,strict=True):
                row=rows[i];prior=x[h];target=row['col']
                cases={}
                for k in ['NU','NA','NR']:
                    u=row['pred'][k]
                    if len(u)==1 and u[0]!=prior:
                        cases[k]='fix'if u[0]==target else 'harm'if prior==target else 'other'
                samples.append([i,prior,target,cases])
        leaks[method]=samples
    return leaks
def score():
    assert sha(lock)=='c37a727d138ae1e6fe57c2e0a83f9a0754ae9b44d57659a47fd676be37d7121d'
    proposed=sealed()
    compare(proposed)
    import job
    job.check()
    rows,pairs=addresses(proposed)
    groups={'all':rows,'safe':[v for v in rows if not v['risk']],'no16':[v for v in rows if v['doc']!='t16']}
    groups.update({k:[v for v in rows if v[k]]for k in ['table','mixed','multi']})
    groups['fig']=[v for v in rows if not v['table']]
    assert len(groups['multi'])==359
    stats={s:dict(n=len(sub),counts=figures(sub))for s,sub in groups.items()}
    byp=defaultdict(list)
    for z in rows:byp[z['doc'],z['p']].append(z)
    repeats={}
    for k in schemes:
        agree=[r for r in byp.values() if len(r)>1 and len(r[0]['pred'][k])==1 and all(q['pred'][k]==r[0]['pred'][k]for q in r)]
        repeats[k]=[[r[0]['ix'],len(r),sum(q['result'][k]=='wrong'for q in r),r[0]['mixed']]for r in agree]
    def select(left,right):
        return {step:[r['ix']for r in rows if r['result'][a]=='ok'and r['result'][b]!='ok']for step,a,b in [('gain',right,left),('lost',left,right)]}
    change={a+'_'+b:select(a,b)for a,b in [('NU','NA'),('NA','NR'),('NU','NR')]+[('P'+k,'N'+k)for k in 'UAR']}
    return dict(stats=stats,rows=rows,pairs=pairs,repeats=repeats,changes=change,leaks=test_again(rows))
def show(r):
    for k,v in r['stats'].items():
        print(k,v['n'],'ok wrong tie_in tie_out empty macro_ok(%) docs')
        for j,tot in v['counts'].items():
            if k=='all' or j[0]in 'NP':print(j,*tot[:5],round(100*float(Fraction(tot[5])),2),tot[6])
    print('pairs',len(r['pairs']))
    for mode in 'AR':
        q=[x for x in r['pairs']if len(x[mode])==1]
        print(mode,len(q),sum(v[mode]==[v['truth']]for v in q),sorted({x['ix']for x in q}))
    print('repeat', [(k,len(q),sum(t[2]>0 for t in q),sum(t[2]for t in q))for k,q in r['repeats'].items()])
    print('changes',r['changes'])
    print('leaks',[(k,len(q),[t for t in q if t[-1]])for k,q in r['leaks'].items()])
if __name__=='__main__':
    assert __debug__
    mode,=sys.argv[1:]
    if mode in ('run','check'):
        r=score()
        if mode=='run':write(record,r)
        assert read(record)==r
        print(sha(record))
    elif mode=='show':show(read(record))
    else:raise ValueError(mode)
