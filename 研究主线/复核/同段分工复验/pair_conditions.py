"""Post-hoc audit of archived pair scores. Only Python standard library. No reader access."""
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
import hashlib,json,sys,zipfile,math,statistics
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'一段里的不同用处'
sys.path.insert(0,str(ROOT))
from kunming_votes import matrix
NAMES=['T','Tqwen0','Tqwen12']
OTHER=['Tdec12','Tbloom12','Tsmol16']
TEST={'h4','h5','h7','i4','i5','i7','t5','t6'}
TOL=1.e-8
TASKS=['given_distinct','given_reuse','all_distinct','all_reuse']
def load(p):
    return json.loads(p.read_bytes())
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sign(d):
    return int(d>TOL)-int(d< -TOL)
def audit(x,y,a,b,typ):
    # Four comparison domains. The correct answer is (a,b), a!=b.
    m=len(x);cols=list(range(m))
    assert a!=b and min(a,b)>=0 and len(y)==m
    p,q=x[a]-x[b],y[b]-y[a]
    gap=p+q
    first=sum(int(x[k]>x[a]+TOL)for k in cols)
    second=sum(int(y[k]>y[b]+TOL)for k in cols)
    def delta(u,v):
        return (x[a]-x[u])+(y[b]-y[v])
    def better(xs):
        return min((delta(u,v),u,v)for u,v in xs if (u,v)!=(a,b))
    repeat=min((x[a]-x[z],z,b)for z in cols if z!=a)
    repeat=min(repeat,min((y[b]-y[z],a,z) for z in cols if z!=b))
    limited=better(product([a,b],repeat=2))
    all_rep=better(product(cols,repeat=2))
    distinct=better((u,v)for u,v in product(cols,repeat=2)if u!=v)
    rx=sorted(cols,key=lambda i:-x[i])[:3];ry=sorted(cols,key=lambda i:-y[i])[:3]
    direct=better((u,v)for u,v in product(rx,ry)if u!=v)
    assert abs(direct[0]-distinct[0])<1e-14
    assert (limited[0]>TOL)==(min(p,q)>TOL)
    assert (all_rep[0]>TOL)==(repeat[0]>TOL)==(limited[0]>TOL and distinct[0]>TOL)
    alt=[(gap,b,a),limited,distinct,all_rep]
    bad=[]
    if gap>TOL:
        for k in cols:
            if k in (a,b):continue
            alone=min((x[a]-x[k],k,b),(y[b]-y[k],a,k))
            opt=min(alone,(delta(b,k),b,k),(delta(k,a),k,a))
            if opt[0]<=TOL:
                bad.append(dict(k=k,kind=typ.get(k),different_kind=(None if k not in typ else typ[k] not in {typ[a],typ[b]}),
                                path_only=alone[0]>TOL,gap=opt[0],alt=list(opt[1:])))
        assert (not bad)==(distinct[0]>TOL)
    return dict(gaps=[z[0]for z in alt],alternatives=[list(z[1:])for z in alt],sign=[sign(z[0])for z in alt],
                local=[p,q],local_sign=[sign(p),sign(q)],higher_all=[first,second],
                in_pool_wins_strict=(x[a]>x[b] and y[b]>y[a]),bad=bad)
def summarize(items):
    n=len(items)
    groups=defaultdict(list)
    for code,s in items:groups[code].append(s)
    out=dict(n=n,docs=len(groups),counts={},macro={},wins_by_doc={})
    for k,t in enumerate(TASKS):
        out['counts'][t]=[sum(s['sign'][k]==v for code,s in items) for v in (1,0,-1)]
        out['macro'][t]=statistics.mean(sum(s['sign'][k]==1 for s in arr)/len(arr) for arr in groups.values()) if n else None
    for code,arr in groups.items():
        out['wins_by_doc'][code]=[len(arr)]+[sum(s['sign'][k]==1 for s in arr) for k in range(4)]
    winning=[s for _,s in items if s['sign'][0]==1]
    out['categories']=dict(Counter(''.join('Y' if a==1 else 'N' for a in s['sign'][1:3])for s in winning))
    out['locals']=dict(Counter(str(s['local_sign'])for s in winning))
    out['same_preference']=sum(min(s['local_sign'])==-1 for s in winning)
    out['tie_in_given']=sum(min(s['local_sign'])==0 for s in winning)
    out['n_external']=dict(sorted(Counter(str(len(s['bad']))for s in winning).items()))
    out['blocked']=sum(bool(s['bad'])for s in winning)
    out['any_path_only']=sum(any(b['path_only']for b in s['bad']) for s in winning)
    out['only_path']=sum(bool(s['bad']) and all(b['path_only']for b in s['bad']) for s in winning)
    out['all_known_different']=sum(bool(s['bad']) and all(b['different_kind'] for b in s['bad']) for s in winning)
    out['unknown_type']=sum(any(b['kind'] is None for b in s['bad']) for s in winning)
    out['higher_two']=sum(min(s['higher_all'])>0 for s in winning)
    assert out['categories'].get('YY',0)==out['counts']['all_reuse'][0]
    assert out['counts']['given_reuse'][0]+out['same_preference']+out['tie_in_given']==len(winning)
    return out
def run():
    out=dict(order=TASKS,counts_order=['win','tie','loss'],groups={},inputs={},records={})
    baseline=load(ROOT/'两批逐项影响.json')
    previous=load(OLD/'三法逐对.json')
    for home,archive,seal,old in [(ROOT,'全体提议/combined.npz','全体提议封存.json',False),
                                (OLD,'相同输入/fixed.npz','相同输入封存.json',True)]:
        name='old' if old else 'new'
        inputs=out['inputs'][name]={}
        for f,s in [(archive,seal),('answers.json','材料封存.json')]:
            inputs[f]=digest(home/f)
            assert inputs[f]==load(home/s)['files'][f]
        material=load(home/'answers.json')
        assert len(material)==(17 if old else 33)
        if old:assert TEST<set(material)
        with zipfile.ZipFile(home/archive)as z:
            for code,item in material.items():
                group='new' if not old else 'held' if code in TEST else 'develop'
                slots=item['slots'];m=item['m'];n=len(slots)
                typ={}
                for r in slots:
                    assert r['kind']==typ.setdefault(r['j'],r['kind']) and 0<=r['j']<m
                selected=[(i,j)for i,j in combinations(range(n),2) if slots[i]['p']==slots[j]['p']
                          and not(slots[i]['risk']or slots[j]['risk']) and slots[j]['at']-slots[i]['at']>=8
                          and slots[i]['j']!=slots[j]['j']]
                if old:assert selected==[(e['i'],e['j'])for e in previous[code] if e['main']]
                rec=out['records'].setdefault(group,{})[code]=[]
                for i,j in selected:
                    rec.append(dict(i=i,j=j,p=slots[i]['p'],a=slots[i]['j'],b=slots[j]['j'],
                                    same_kind=slots[i]['kind']==slots[j]['kind'],methods={}))
                for label in NAMES+(OTHER if old else []):
                    arr=matrix(z,code+'_b_'+label,n,m)
                    for k,e in enumerate(rec):
                        row=lambda i:arr[m*i:m*(i+1)]
                        v=audit(row(e['i']),row(e['j']),e['a'],e['b'],typ)
                        if old and label in NAMES:
                            t=[a for a in previous[code] if a['main']][k]
                            assert abs(v['gaps'][0]-t['gap']['b_'+label])<1e-12
                        e['methods'][label]=v
    for group,docs in out['records'].items():
        block=out['groups'][group]={}
        for label in NAMES+([] if group=='new' else OTHER):
            s=summarize([(c,e['methods'][label]) for c,rows in docs.items()for e in rows])
            block[label]=s
            if group!='develop' and label in NAMES:
                q=baseline['old' if group=='held' else 'new']['methods']['b_'+label]['original']
                assert [q.get(t,0) for t in ('positive','unclear','negative')]==s['counts'][TASKS[0]]
                assert q['pairs']==s['n']
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    out=run();f=ROOT/'两项各一次.json'
    if sys.argv[1]=='--make':
        with f.open('x',encoding='utf8')as g:json.dump(out,g,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert out==load(f)
    for group,methods in out['groups'].items():
        for label,q in methods.items():
            print(group,label,q['n'],q['docs'],list(q['counts'].values()),q['categories'],q['same_preference'],q['tie_in_given'],q['higher_two'],q['any_path_only'],q['only_path'])
            if group=='new':print('means',[round(w,4)for w in q['macro'].values()],q['n_external'])
