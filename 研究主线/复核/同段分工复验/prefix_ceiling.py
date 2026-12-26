"""Exact collisions, prefix extensions, and exchangeability checks. No model generation."""
import sys,json
from itertools import combinations
from statistics import fmean
from collections import Counter,defaultdict
from pathlib import Path
import triple_verify as tv
from triple_verify import D,parse,digest,Tokenizer,np,psutil

def read():
    check=parse(D/'三处同源复核.json')
    assert digest(D/'三处同源复核.json')=='3573e043a36fb019f3765a7ad4c93d72964eeaa0997704ef50e75fec70ea73b5'
    assert digest(D/'三处同文前.md')=='e7a733cdd21b9569486bdd4f7b50e5316861c26b50c935d10fb03f306594ccbe'
    files,z=tv.check_run(D/'三处同源程序1')
    assert digest(D/'triple_verify.py')==check['hashes']['triple_verify.py']
    tags=parse(D/'自动选词复核.json')['rows']
    old=parse(files['old.json'])
    pack=parse(files['pack.json'])
    off=parse(files['tap.json'])['offsets']
    enc=Tokenizer.from_file(str(files['tokenizer.json']))
    enc.no_truncation()
    enc.no_padding()
    pos={}
    s=0
    for d,g in pack.items():
        pos[d]=s
        s+=len(g['p'])+len(g['f'])
    rec=[]
    X=[]
    with files['qwen-h12.bin'].open('rb')as f:
        for i,c in enumerate(old):
            d,p=c['doc'],c['p']
            text=pack[d]['p'][p]
            end=c['at']+5
            ids,last,cut=z['sites'][i][0]
            seq=enc.encode(text,add_special_tokens=False).ids
            prefix=tuple(seq[:last+1])
            assert cut and prefix==tuple(enc.encode(text[:end],add_special_tokens=False).ids)
            assert list(prefix[-len(ids):])==ids
            start=off[pos[d]+p]+last+1-len(ids)
            f.seek(start*4096)
            X.append(np.frombuffer(f.read(4096*len(ids)),dtype='<f4').reshape(-1,1024).mean(0,dtype='float64'))
            rec.append((d,prefix,tuple(map(ord,text[end:]))+(-1,),tags[i]['gold'],tags[i]['risk']))
    return np.stack(X),rec,[x for x in check['trials'] if x['reader']=='mark'and x['across']],z

def compute():
    X,rec,tri,sim=read()
    groups=defaultdict(list)
    for i,(doc,pref,*_) in enumerate(rec):groups[(doc,pref)].append(i)
    assert len(groups)==586
    grouped=np.empty_like(X)
    inspected=[]
    for (doc,key),indices in groups.items():
        grouped[indices]=X[indices].mean(0)
        if len(indices)>1:
            largest=max(float(abs(X[i]-X[j]).max()) for i,j in combinations(indices,2))
            inspected.append([doc,indices,[rec[i][3]for i in indices],largest])
    def units(A):return A/np.linalg.norm(A,axis=1)[:,None]
    z=units(grouped)
    original=units(X)
    base={(i,j):p[1]for i,j,p,_ in sim['pairs'] if p}
    assert all(abs(float(original[i]@original[j])-v)<1e-12 for (i,j),v in base.items())
    label=[0]*len(rec)
    for n,indices in enumerate(groups.values()):
        for i in indices:label[i]=n
    stats=Counter()
    changed=[]
    limits=defaultdict(lambda:defaultdict(Counter))
    ordered=defaultdict(lambda:defaultdict(Counter))
    for r in tri:
        trip=r['ids']
        true=tv.TYPES.index(r['shape'])
        pairs=list(combinations(trip,2))
        values=[float(z[i]@z[j])for i,j in pairs]
        top=tv.grade(values,true)[0]
        start=r['best'][1]
        if start!=top:changed.append([trip,start,top])
        names=tuple(label[i]for i in trip)
        n=len(set(names))
        types=[tuple(sorted([label[i],label[j]])) for i,j in pairs]
        group=sorted(names)
        kind='distinct' if n==3 else 'all_repeat' if n==1 else (
             'same_source' if types[true][0]==types[true][1] else 'mixed_source')
        stats[kind]+=1
        ordered[r['d']][names][true]+=1
        limits[r['d']][tuple(group)][types[true]]+=1
    rows={}
    for d,subjects in limits.items():
        unique=0;split=0;total=0
        for group,count in subjects.items():
            sizes=Counter(combinations(group,2))
            total+=sum(count.values())
            unique+=max((count[k]for k,v in sizes.items()if v==1),default=0)
            split+=max((count[k]/v for k,v in sizes.items()))
        slot=sum(max(h.values())for h in ordered[d].values())
        rows[d]=[total,unique,split,slot]
    sums=list(map(sum,zip(*rows.values())))
    macro=[fmean(row[t]/row[0]for row in rows.values())for t in [1,2,3]]
    def resolve(all_rows):
        eligible=[i for i,r in enumerate(rec) if all_rows or not r[4]]
        def groups_after(k):
            t=defaultdict(Counter)
            for i in eligible:
                d,p,s,g,_=rec[i]
                t[d,p,s[:k]][g]+=1
            return t
        def upper(t):
            return [len(t),sum(sum(c.values())for c in t.values()if len(c)==1),sum(max(c.values())for c in t.values())]
        hist=Counter(); witnesses={}
        for i in eligible:
            d,p,s,g,_=rec[i]
            others=[j for j in groups[d,p] if j in eligible and rec[j][3]!=g]
            need=0
            for j in others:
                other=rec[j][2]
                first=next((k for k,(x,y)in enumerate(zip(s,other),1)if x!=y),-1)
                if first<0:need=-1;break
                need=max(need,first)
            hist[need]+=1
            if need:witnesses[i]=[need,others]
        maxread=max(hist)
        cuts={str(k):upper(groups_after(k))for k in sorted(set([0,1,2,4,8,16,maxread]+[v for v in hist if v>=0]))}
        assert cuts[str(maxread)][1]==len(eligible)-hist[-1]
        return dict(hist=hist,cuts=cuts,examples=witnesses)
    return dict(hashes={p.name:digest(p)for p in (Path(__file__),D/'三处同文前.md',D/'三处同源复核.json')},
                classes=len(groups),shared=inspected,changes=changed,tri=stats,ceiling=rows,total=sums,macro=macro,
                all=resolve(True),clear=resolve(False))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['make'],['check'])
    data=compute()
    out=D/'三处同文复核.json'
    blob=(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n').encode()
    if sys.argv[1]=='make':
        with out.open('xb')as f:f.write(blob)
    assert blob==out.read_bytes()
    print(data['classes'],len(data['shared']),max(v[-1]for v in data['shared']),len(data['changes']))
    print(data['tri'],data['total'],data['macro'])
    for k in ('all','clear'):
        print(k,data[k]['hist'],data[k]['cuts'])
    print('OK',psutil.Process().memory_info().peak_wset//2**20,'MiB')
