"""Independent XML join, rectangular assignment and one-source-at-a-time audits."""
import os
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from collections import Counter,defaultdict
from xml.etree import ElementTree as ET
from pathlib import Path
from itertools import groupby
import sys,json,math
from job import F,P,sha,check,d,addresses,scores,groups,seal
import psutil
import numpy as np
from scipy.optimize import linear_sum_assignment as solve
keynames=('T1','T2','S1','S2','H1','H2')
out=F/'verified.json'
plan=F/'audit.lock.json'
job=P/'漏名程序1'
def plain(e):
    return ' '.join(''.join(e.itertext()).split())
def blocks():
    """Verify presence, ordinal, source and native caption identity, not author intent."""
    facts=d.read(P/'原件逐处.json')
    files=d.read(P/'原件范围.json')
    labels=addresses()
    rows=d.read(scores)
    blinded=d.read(groups)
    assert len(files)==len(facts)==33 and len(labels)==len(rows)==len(blinded)==637
    assert [i for i,r in enumerate(labels)if r['risk']!='0']==[477,478]
    offset=0
    for doc,batch in groupby(labels,key=lambda a:a['doc']):
        data=facts[doc]
        meta=files[doc]
        f=P/meta['path']
        assert sha(f)==meta['sha']
        root=ET.fromstring(f.read_bytes())
        ps=root.find('.//body').findall('.//p')
        doi=root.find('.//article-meta/article-id[@pub-id-type="doi"]').text
        allids={x.get('id')for t in ['fig','table-wrap']for x in root.iter(t)}
        slots=[x['id']for x in data['objects']]
        n=len(slots)
        assert n==len(set(slots)) and set(slots)<=allids
        for p,sub in groupby(batch,key=lambda a:int(a['p'])):
            rs=list(sub)
            rec=data['paragraphs'][p]
            body,={int(u['body_p'])for u in rs}
            par=ps[body]
            assert plain(par)==' '.join(rec['text'].split())
            refs=[x for x in par.iter('xref') if x.get('ref-type')in ('fig','table')]
            ix=list(range(offset,offset+len(rs)))
            assert len(rs)==len(refs)
            order=list(dict.fromkeys(x.get('rid')for x in refs))
            code=[order.index(x.get('rid'))for x in refs]
            truth=[slots.index(x) for x in order]
            prompt=[]
            for i,(ref,u,j,a) in enumerate(zip(refs,rs,ix,code,strict=True)):
                assert [int(u[k])for k in ('global','p','m','col')]==[j,p,i,truth[a]]
                assert u['rid']==ref.get('rid')==rec['targets'][i]
                assert u['label']==plain(ref) and u['doi']==doi and a==blinded[j]
                recs=rows[j]
                assert recs[:3]==[doc,p,i] and len(recs[5])==6
                z=recs[5][3]
                assert z[0]==min(recs[3]+16,recs[4])
                assert all(len(t)==n and all(map(math.isfinite,t))for t in z[3:6])
                prompt.append((z[5],z[3],z[4]))
            offset+=len(rs)
            yield doc,p,body,ix,code,truth,prompt
    assert offset==637

def optimum(c):
    ii,jj=solve(c)
    assert len(ii)==c.shape[0]
    return int(c[ii,jj].sum())
def independent(prompt,code,truth,beta):
    """k=1/2 equivalent to fewer than k columns strictly better outside tolerance."""
    k=beta%2+1
    n=len(prompt[0][0])
    g=len(truth)
    sets=[]
    for z in prompt:
        y=z[beta//2]
        sets.append([j for j,v in enumerate(y)if sum(v<w-1.e-8 for w in y)<k])
    c=np.zeros((g,n),dtype=np.int64)
    for a,row in zip(code,sets,strict=True):
        c[a,:]+=1
        c[a,row]-=1
    val=optimum(c)
    # Re-solve the rectangular problem with row forced by prohibiting every other column.
    mc=np.empty_like(c)
    for a in range(g):
        for col in range(n):
            u=c.copy()
            u[a,:]=len(code)+1
            u[a,col]=c[a,col]
            mc[a,col]=optimum(u)
            assert mc[a,col]<=len(code)
    assert np.all(mc.min(axis=1)==val)
    return [sets,c.tolist(),val,mc.tolist()]

def evaluate(a,code,truth,ix):
    sets,c,m,M=a
    own=[v[j]for v,j in zip(c,truth)]
    e=sum(own)
    assert 0<=m<=e
    lost=[i for i,k,s in zip(ix,code,sets,strict=True)if truth[k]not in s]
    assert len(lost)==e
    by=[]
    for g,y in enumerate(truth):
        members=[q for q,k in enumerate(code)if k==g]
        full=own[g]==0
        lock=sum(sets[q]==[y] for q in members)
        delta=M[g][y]-m
        assert 0<=delta<=e-m
        row=dict(hits=len(members)-own[g],size=len(members),all_in=full,locked=lock,delta=delta)
        for name,limit in [('min',m),('plus',m+1),('pub',e)]:
            options=[j for j,b in enumerate(M[g])if b<=limit]
            reject=y not in options
            assert bool(options) and (name!='pub'or not reject)
            if name=='min' and full and reject:
                assert e>=lock+1 and (not lock or m>=lock)
            row[name]=[len(options),int(reject),options[0]if len(options)==1 else None]
        by.append(row)
    return dict(short=sets,miss=lost,cost=c,m=m,e=e,M=M,groups=by)
def total(rows):
    v=Counter()
    docs=defaultdict(Counter)
    for doc,z in rows:
        e,m=z['e'],z['m']
        g=len(z['groups'])
        w=docs[doc]
        w.update(dict(par=1,grp=g,ref=len(z['short']),width=sum(map(len,z['short'])),
          misses=e,zero=int(m==0),hidden=int(m==0<e),perfect=int(e==0),excl=int(m<e),one=int(e==1),
          onehidden=int(m==0 and e==1),extra=int(e-m>1),slack=e-m))
        for t in ('min','plus','pub'):
            w[t+'_unique_par']+=int(all(r[t][0]==1 for r in z['groups']))
            w[t+'_unique_right_par']+=int(all(r[t][:2]==[1,0]for r in z['groups']))
            w[t+'_collateral_par']+=int(any(r['all_in']and r[t][1]for r in z['groups']))
            w[t+'_one_par']+=int(e==1 and any(r['all_in']and r[t][1]for r in z['groups']))
            w[t+'_one_wrong_par']+=int(e==1 and any(r['all_in']and r[t][:2]==[1,1]for r in z['groups']))
            for r in z['groups']:
                size,ex,_=r[t]
                bad=bool(r['all_in']and ex)
                info=dict(unique=size==1,unique_wrong=size==1 and ex,unique_right=size==1 and not ex,
                          removed=ex,collateral=bad,forced_single=bool(bad and size==1),collateral_locked=bad and r['locked']>0,
                          one_bad=bad and e==1,one_wrong=bad and e==1 and size==1,
                          false_bound=bad and e-m==1 and r['locked']>0,full=r['all_in'],one_full=e==1 and r['all_in'])
                for k,flag in info.items():
                    w[t+'_'+k]+=int(flag)
                    w[t+'_'+k+'_refs']+=int(flag)*r['size']
    for w in docs.values():v.update(w)
    return dict(counts=dict(v),articles={k:dict(u) for k,u in docs.items()})
def compute():
    check()
    assert sha(seal)=='dd930bc96e510b89de903c489b1987c6477a865ba9df03636a6aaee8f72f0040'
    records=[]
    for doc,p,body,ix,code,truth,prompt in blocks():
        report={}
        for i,k in enumerate(keynames):
            x=independent(prompt,code,truth,i)
            report[k]=evaluate(x,code,truth,ix)
        records.append(dict(doc=doc,p=p,body=body,ix=ix,code=code,truth=truth,variants=report))
    assert len(records)==408
    summary={}
    for name,skip in [('all',set()),('safe',{477,478})]:
        keep=[r for r in records if len(r['ix'])>1 and not skip.intersection(r['ix'])]
        assert len(keep)==(129 if skip else 130)
        summary[name]={k:total([(r['doc'],r['variants'][k])for r in keep])for k in keynames}
    return dict(rows=records,summary=summary)
def compare(result):
    check()
    b=job/'output'
    r=d.read(b/'receipt.json')
    assert r['exit']==0 and r['source']==sha(job/'cue.py') and r['output']==sha(b/'cues.json')
    assert r['unchanged']and not r['extra']and r['run']==sha(job/'run.json')
    other=d.read(b/'cues.json')
    assert len(other)==len(result['rows'])==408
    matrices=entries=mentions=0
    for (doc,p,v),rec in zip(other,result['rows'],strict=True):
        assert [doc,p]==[rec['doc'],rec['p']]
        for k,a in zip(keynames,v,strict=True):
            s=rec['variants'][k]
            assert a==[s[vv]for vv in ['short','cost','m','M']],(doc,p,k)
            matrices+=1;entries+=sum(map(len,s['M']));mentions+=len(s['short'])
    print('matched',matrices,entries,mentions)
def display(result):
    for name,parts in result['summary'].items():
        for k,obj in parts.items():
            z=obj['counts']
            print(name,k,*(z[x]for x in ['par','grp','ref','width','misses','zero','hidden','excl','one','onehidden','min_full','min_collateral','min_forced_single','min_collateral_locked','min_one_bad','min_one_wrong','min_false_bound','plus_collateral','pub_unique']))
if __name__=='__main__':
    assert __debug__
    mode,=sys.argv[1:]
    if mode=='lock':
        check()
        d.write(plan,dict(utc=d.utc(),seal=sha(seal),audit=sha(Path(__file__))))
    else:
        assert mode in ('run','check','show','compare')
        assert sha(Path(__file__))==d.read(plan)['audit']
        if mode in ('run','check'):
            assert psutil.virtual_memory().available>2100*2**20
            value=compute()
            if mode=='run':d.write(out,value)
            assert d.read(out)==value
            print('verified XML & scores',sha(out),psutil.Process().memory_info().peak_wset//2**20)
        if mode=='compare':compare(d.read(out))
        if mode=='show':display(d.read(out))
