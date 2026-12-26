"""After the uniform trace lock only. Same-address matches and joint operands are separate."""
from pathlib import Path
import sys
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent))
from corpus import *
import numpy as np
EPS=1e-8
metrics=['a12','aend','h12','hend','word','near','copy']
stages=['prior','one','end']
def do(m,k,q,rec,tk):
    h=q['hash'];g=q['graph'];key=m+'-'+h
    t=rec['traces'][key]
    L=t['spans'];index={tuple(v[:2]):i for i,v in enumerate(L)}
    path=A/'reads'/(key+'.npz')
    assert sha(path)==t['sha']
    with np.load(path,allow_pickle=False)as f:
        y={k:f[k]for k in f.files}
    time={int(a):i for i,a in enumerate(y['T'])}
    group='roles' if (A/'text'/(h+'.txt')).exists() else 'new'
    s=(B/group/'text'/(h+'.txt')).read_bytes().decode()
    o=read(B/('runs_'+group)/m/h/'output.json')
    ids=o['ids'];off=o['offsets']
    assert sha_text(s)==h and ids==tk.encode(s,add_special_tokens=False).ids
    def address(q):
        a,b=g['printed'][q]['span']
        assert s[a:b]==g['printed'][q]['value']
        return index[a,b]
    out={}
    for name,tests in [('written',g['test']),('row',g.get('alternative_recompute',{}))]:
        for target,source in tests.items():
            j=address(target);corr=[address(k)for k in source];size=len(corr)
            a,b,_,c,d,x=L[j];cand=[i for i in range(j)if L[i][4]<c]
            assert set(corr)<=set(cand)
            def exact(i):
                aa,bb,_,cc,dd,_=L[i]
                return off[cc][0]==aa and off[dd][1]==bb
            rec=out[name+'/'+target]=dict(target=target,source=source,indices=[j,corr],n=len(cand),
                exact=[exact(i)for i in [j]+corr],same=[i for i in cand if L[i][-1]==x],
                output=[dict(t=r,rank=o['rank'][r-1],logp=o['logp'][r-1],top=ids[r]==o['best'][r-1],
                             chars=s[slice(*off[r])])for r in range(c,d+1)])
            for stage,step,ch in zip(stages,[c-1,c,d],[a,min(off[c][1],b),b]):
                v=rec[stage]=dict(causal=tk.encode(s[:ch],add_special_tokens=False).ids==ids[:step+1],scores={})
                for met in metrics:
                    if met=='copy' and stage!='end':continue
                    if met=='near':score={i:i for i in cand}
                    elif met=='copy':score={i:i+len(L)*(L[i][-1]==x)for i in cand}
                    else:score={i:float(y[met][j if met=='word'else time[step],i])for i in cand}
                    best=sorted(score,key=score.get,reverse=True)[:size]
                    ranks=[1+sum(score[i]>=score[l]-EPS for i in cand if i!=l)for l in corr]
                    v['scores'][met]=dict(r=ranks,pick=best,top=max(ranks)<=size)
                    if max(ranks)<=size:assert set(best)==set(corr)
    return out
def main(write):
    z=read(A/'reads/record.json')
    assert sha(A/'collected.json')==z['parent']and sha(A/'observe.py')==z['program']
    assert read(A/'inventory.json')['graph']==sha(A/'reference.json')
    g=read(A/'reference.json');tk=tokenizers()
    out={m:{k:do(m,k,q,z,tk[m])for k,q in g.items()}for m in K}
    summary={}
    for m,rows in out.items():
        summary[m]={}
        for size in (1,2):
            cases=[a for v in rows.values()for k,a in v.items()if len(a['source'])==size and k.startswith('written/')]
            q=summary[m][str(size)]={}
            for stage in stages:
                q[stage]=dict(n=len(cases),causal=sum(v[stage]['causal']for v in cases),clean=sum(v[stage]['causal']and all(v['exact'])for v in cases),
                    hits={met:sum(v[stage]['scores'][met]['top']for v in cases)for met in cases[0][stage]['scores']})
        a=rows['o40']
        print(m,'pairs', [summary[m]['2'][s]['hits']for s in stages])
        print('o40',[(k,v['n'],[v['prior']['scores'][j]['r']for j in metrics[:4]]) for k,v in a.items()if len(v['source'])==2])
    record=dict(source=sha(Path(__file__)),graph=sha(A/'reference.json'),traces=sha(A/'reads/record.json'),summary=summary,papers=out)
    path=A/'analysis.json'
    if write:put(path,record)
    assert read(path)==record
    print(sha(path))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    main(sys.argv[1]=='write')
