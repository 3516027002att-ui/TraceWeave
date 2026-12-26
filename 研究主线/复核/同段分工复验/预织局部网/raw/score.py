"""Researcher scores only after all raw traces and all dense proposal matrices are frozen."""
from launch import B,N,C,K,T,R,check,base,read,write,sha,sys
from ref import docs,private
import math,csv,io
E=1e-8
def measure(rows,ref):
    out={}
    for group,which in [('singles','single'),('joint','joint')]:
        records={}
        for name,(t,*src) in ref[group].items():
            a=rows[t]
            assert len(a)==t and all(math.isfinite(q)for q in a)
            ranks=[sum(q>=a[j]-E for q in a)for j in src]
            records[name]=dict(target=t,sources=src,ranks=ranks,needed=max(ranks),
                  top=[i for i in range(t)if sum(x>a[i]+E for x in a)<2])
        out[which]=records
    out.update(first=sorted(s for s,q in out['single'].items()if q['needed']<=1),
               second=sorted(s for s,q in out['single'].items()if q['needed']<=2),
               both=sorted(s for s,q in out['joint'].items()if q['needed']<=2))
    return out
def gain(row,old):
    x,y=[set(z['first']) for z in (row,old)]
    return dict(new=sorted(x-y),lost=sorted(y-x),passes=y<x)
def predictions(out,ix):
    assert len(out['ids'])==len(out['best'])==len(out['offsets'])==len(out['logz'])==len(out['maxlogit'])
    n=len(out['ids'])-1
    assert len(out['true_logit'])==len(out['logp'])==len(out['rank'])==n
    for j,r in enumerate(out['rank']):
        assert r>0 and abs(out['logp'][j]-(out['true_logit'][j]-out['logz'][j]))<1e-10
        assert out['logp'][j]<=0 and (r==1)==(out['true_logit'][j]==out['maxlogit'][j])
        assert out['true_logit'][j]<=out['maxlogit'][j]<=out['logz'][j]
    def stats(ids):
        points=[j-1 for j in ids if j>0]
        return dict(n=len(points),best=sum(out['best'][j]==out['ids'][j+1]for j in points),
                    top5=sum(out['rank'][j]<=5 for j in points),nats=-sum(out['logp'][j]for j in points))
    return dict(all=stats(range(n+1)),parts=[stats(x)for x in ix])
def run():
    check()
    g=private()
    assert read(B/'private.json')==g
    ret={}
    for t in T:
        ret[t]={}
        for k in K:
            folder=B/t/k
            scores=read(folder/'scores.json');out=read(folder/'output.json')
            assert scores['spans']==[x['span']for x in g[t]['rows']]
            r=scores['scores']
            assert len(r)==17 and all(len(x)==len(g[t]['rows'])and all(i==len(v)for i,v in enumerate(x))for x in r.values())
            if t=='w01':
                old=read(C/(k+'.proposals.json'))['stream']
                for m in ('density12','mean12'):
                    assert max(abs(a-b)for u,v in zip(r[m],old[m],strict=True)for a,b in zip(u,v,strict=True))<1e-10
                assert read(C/(k+'.input.json'))['ids']==[out['ids']]
                assert scores['used']==read(C/(k+'.input.json'))['slots'][0]
            f={m:measure(v,g[t])for m,v in r.items()}
            comparison={'primary':gain(f['density12'],f['word']),
                        'combine':gain(f['weighted12'],f['prior12']),
                        'end_combine':gain(f['weightedend'],f['priorend'])}
            ret[t][k]=dict(files={a:sha(folder/a)for a in ['observe.json','read.json']},methods=f,
                    predictions=predictions(out,scores['used']),comparison=comparison)
    return dict(lock=sha(R),articles=ret,passes={k:{m:all(ret[t][k]['comparison'][m]['passes']for t in T)
                for m in ('primary','combine','end_combine')}for k in K})
def tab(r):
    buf=io.StringIO(newline='')
    w=csv.writer(buf,delimiter='\t',lineterminator='\n')
    w.writerow(['text','model','reader','unique_top1','in_top2','joint_top2','top1_hits','joint_hits'])
    for t,a in r['articles'].items():
        for k,d in a.items():
            for m,s in d['methods'].items():
                w.writerow([t,k,m,len(s['first']),len(s['second']),len(s['both']),' '.join(s['first']),' '.join(s['both'])])
    return buf.getvalue()
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    s=run();v=tab(s)
    if sys.argv[1]=='write':
        write(B/'comparison.json',s)
        with (B/'summary.tsv').open('x',encoding='utf-8-sig',newline='')as f:f.write(v)
    assert read(B/'comparison.json')==s and (B/'summary.tsv').read_text(encoding='utf-8-sig')==v
    print(s['passes'])
    for t,d in s['articles'].items():
        for k,a in d.items():
            print(t,k,a['predictions']['all'],{m:[len(r[tag])for tag in ('first','second','both')]for m,r in a['methods'].items()
                         if m in ('word','previous','density12','densityend','weighted12','prior12','predicted','mean12')})
