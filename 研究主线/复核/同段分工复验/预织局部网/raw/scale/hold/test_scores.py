"""Reference-side scoring of previously sealed, unrestricted prefix proposals."""
from rank_job import *
from statistics import mean
import numpy as np
from tokenizers import Tokenizer
TEXT=['word','near','early','strong','match','cross','row','tree']
ALL=TEXT+['a12','endatt','tree12','treeend']
WAYS=['prose_first','table_first']
def resample(x,y):
    a=x-y;R=dict(mean=float(a.mean()),win=int((a>0).sum()),loss=int((a<0).sum()),tie=int((a==0).sum()))
    if len(a)>=5:
        rng=np.random.default_rng(241224);v=rng.integers(len(a),size=(20000,len(a)))
        R['ci']=np.quantile(a[v].mean(axis=1),[.025,.975]).tolist()
    return R
def stats(rows):
    if not rows:return dict(n=0,papers=0)
    by=collections.defaultdict(list)
    for v in rows:by[v['doi']].append(v)
    a={k:np.array([mean(int(u[k])for u in by[doi])for doi in sorted(by)],dtype='f8')for k in ALL+['correct_top','vocab_top','once','copy','opposite','first','competitive','at_least_two','available','one_layout']}
    micro={k:sum(int(v[k])for v in rows)for k in a}
    macro={k:float(y.mean())for k,y in a.items()}
    top=max(TEXT,key=macro.get)
    out=dict(n=len(rows),papers=len(by),macro=macro,hits=micro,best=top)
    for key,other in [('a12',top),('tree12','tree'),('treeend','tree')]:
        val=out[key]=resample(a[key],a[other])
        val['gain']=sum(v[key]and not v[other]for v in rows)
        val['lost']=sum(v[other]and not v[key]for v in rows)
    if len(by)>=5:
        rng=np.random.default_rng(241224);v=rng.integers(len(by),size=(20000,len(by)))
        for key in ('a12','tree12','treeend'):
            gaps=np.stack([(a[key]-a[k])[v].mean(axis=1)for k in TEXT])
            out[key]['vs_max']=np.quantile(gaps.min(0),[.025,.975]).tolist()
    return out
def score_doc(name,doc,m,tk,folder):
    rows=[];ex=[]
    for group,p in doc['picks'].items():
        mode,way=group.split('_',1);h=p['hash']
        assert way in WAYS and sha(file(h))==h
        s=file(h).read_bytes().decode();r=ROOT/'reads_hold'/m/h
        L=read(r/'read.json')['spans']
        labels={tuple(v[:2]):i for i,v in enumerate(L)}
        o=read(ROOT/'runs_hold'/m/h/'output.json')
        off=o['offsets'];ids=o['ids'];enc=tk.encode(s,add_special_tokens=False)
        assert enc.ids==ids and enc.offsets==[tuple(q)for q in off]
        items=read(folder/(h+'.json'));trace={(q['j'],q['mode']):q for q in items}
        assert len(trace)==len(items)
        def border(j):
            a,b,_,u,v,_=L[j]
            return off[u][0]==a and off[v][1]==b
        def cut(end,t):
            return tk.encode(s[:end],add_special_tokens=False).ids==ids[:t]
        def display(i):return s[slice(*L[i][:2])]
        def dot(i):
            a,b,_,c,d,_=L[i];pos=s.index('.',a,b)+1
            return next((u for u in range(c,d+1)if off[u][0]==pos and off[u][1]<=b and re.fullmatch('[0-9]+',s[slice(*off[u])])),None)
        for e in p['edges']:
            assert e['orientation']==way
            i,j=[labels[tuple(e[k])]for k in ('src','dst')]
            a,b,_,c,d,_=L[j]
            competitors=[v for v in range(j)if L[v][2]=='num'and L[v][4]<c]
            repeats=[v for v in competitors if display(v)==display(j)]
            assert i in competitors
            first=not any(f['group']==e['group']and f['dst']<e['dst']for f in p['edges'])
            t=dot(j);l=dot(i)
            for stage in ('pre','end'):
                common=dict(doi=doc['doi'],doc=name,group=group,stage=stage,h=h,i=i,j=j,first=first,multi=len(repeats)>=2)
                row=trace.get((j,stage))
                why=None
                if not border(i)or not border(j):why='boundary'
                elif display(i)!=display(j):why='different_literal'
                elif stage=='pre'and (t is None or l is None or ids[t]!=ids[l]):why='piece'
                elif stage=='pre'and not cut(off[t][0],t):why='prefix'
                elif stage=='end'and not cut(b,d+1):why='end'
                elif row is None:why='no_candidate'
                if why:
                    ex.append(dict(common,why=why));continue
                assert row['t']==(t if stage=='pre'else d) and set(row['picks'])==set(ALL)
                offered=row['top'];assert set(offered)<=set(competitors)
                assert all(k is None or k in offered for k in row['picks'].values())
                if stage=='end':assert offered==repeats
                else:
                    pool=[k for k in competitors if dot(k)is not None and display(k).split('.')[0]==display(j).split('.')[0]]
                    assert i in pool and len(pool)==row['n']and row['nids']==len({ids[dot(k)]for k in pool})
                    assert set(offered)<=set(pool)
                pos=competitors.index(i);src=L[i][0]
                copy=pos>0 and display(competitors[pos-1])==display(competitors[-1])
                def table(at):
                    a=s.rfind('\n',0,at)+1
                    return '\t'in s[a:at]or '\t'in s[:max(0,a-1)].rsplit('\n',1)[-1]
                opp=table(a)!=table(src)
                if i in offered and len(offered)>=2:
                    ix=offered.index(i)
                    assert copy==bool(row['copied'][ix])and opp==bool(row['cross'][ix])
                layout=sum(table(a)!=table(L[u][0])for u in offered)
                flags={k:y==i for k,y in row['picks'].items()}
                rows.append(dict(common,**flags,once=len(repeats)==1,available=bool(offered),correct_top=i in offered,
                          vocab_top=stage=='pre'and o['best'][t-1]==ids[t],at_least_two=len(offered)>=2,
                          competitive=len(offered)>=2 and row['nids']>=2,copy=copy,opposite=opp,
                          one_layout=layout==1,n= row['n'],best=len(offered),variants=row['nids'],overlap=layout,picks=row['picks']))
    return rows,ex
def score(m,write):
    folder=verify(m)
    tk=Tokenizer.from_file(str(folder_for(m)/'tokenizer.json'));tk.no_padding();tk.no_truncation()
    rows=[];ex=[]
    docs=read(P/'private.json')
    for k,q in docs.items():
        z,miss=score_doc(k,q,m,tk,folder)
        rows.extend(z);ex.extend(miss)
    assert len({(v['doi'],v['group'],v['j'],v['stage'])for v in rows+ex})==len(rows)+len(ex)
    summary={};passed=False
    for way in WAYS:
        for tag in ('base','repeat'):
            group=tag+'_'+way
            for stage in ('pre','end'):
                x=summary[group+'_'+stage]={}
                valid=[u for u in rows if u['group']==group and u['stage']==stage]
                dropped=[u for u in ex if u['group']==group and u['stage']==stage]
                x['excluded']=dict(collections.Counter(t['why']for t in dropped))
                x['excluded_multi']=sum(v['multi']for v in dropped)
                assert len(valid)+len(dropped)==project()['counts'][group+'_n']
                if stage=='pre':
                    filters={'all':lambda v:True,'first':lambda v:v['first'],'competitive':lambda v:v['competitive'],
                             'correct':lambda v:v['competitive']and v['correct_top'],'unique':lambda v:v['competitive']and v['once'],
                             'noncopy':lambda v:v['competitive']and not v['copy'],'copied':lambda v:v['competitive']and v['copy'],
                             'first_multi':lambda v:v['competitive']and v['first'],
                             'many_opp':lambda v:v['competitive']and v['opposite']and v['overlap']>=2,
                             'hard':lambda v:v['competitive']and v['opposite']and v['overlap']>=2 and not v['copy'],
                             'competitive_single_layout':lambda v:v['competitive']and v['one_layout']}
                else:
                    filters={'all':lambda v:True,'multi':lambda v:v['multi'],'noncopy_multi':lambda v:v['multi']and not v['copy'],
                             'hard':lambda v:v['multi']and v['opposite']and v['overlap']>=2}
                for key,fn in filters.items():x[key]=stats([v for v in valid if fn(v)])
                z=x['competitive'if stage=='pre'else 'multi']
                if stage=='pre'and group=='base_prose_first':passed=z['papers']>=10 and z['a12']['vs_max'][0]>0
                if tag=='base'and stage=='pre'or tag=='repeat'and stage=='end':
                    print(m,group,stage,z['papers'],z['n'],z.get('best'),[round(100*z['macro'][field],1)for field in ('strong','tree','a12','tree12','treeend')]if z['n']else [],z.get('a12',{}).get('vs_max'),flush=True)
    out=dict(source=sha(Path(__file__)),blind=sha(folder/'done.json'),graph=sha(P/'private.json'),summary=summary,meets=passed,rows=rows,miss=ex)
    f=P/(m+'.json')
    if write:put(f,out)
    assert read(f)==out
    return dict(score=sha(f),summary=summary,meets=passed)
folder_for=folder
def main(write):
    checkpins()
    for m in Q:verify(m)
    results={m:score(m,write)for m in Q}
    f=P/'summary.json';data=dict(results=results,passes=all(z['meets']for z in results.values()))
    if write:put(f,data)
    assert read(f)==data
    print(sha(f),data['passes'])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['check'],['write'])
    main(sys.argv[1]=='write')
