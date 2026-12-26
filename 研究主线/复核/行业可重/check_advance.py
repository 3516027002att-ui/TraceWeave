"""Use margins against three disjoint classes of wrong assignments to check blind enumeration."""
from check_relax import HERE,S,I,R,data,read,verify,only,EPS,np,json,argparse,Path
from anonymous import MODELS,build,records
from collections import Counter
def decode_old(raw):
    v={}
    for l in raw:
        chunks=l['body'].split('In ')[1:]
        a=[];att=[];mode=0
        for c in chunks:
            names,*clause=c.strip().split('. ')
            a.append((only(names,S),only(names,R),only(names,I)))
            speech=' '.join(clause)
            if 'reviewer' in speech:mode=1
            att.append(-1 if ' was not ' in speech or 'rejected' in speech else int(bool(speech)))
        assert all(sum(i)==1 for i in zip(*a))
        v[l['id']]=(tuple(2*b+c for _,b,c in a),tuple(att),mode)
    return v
def tables(gold):
    rows=read(HERE.parent/'名次解释'/'inputs.json');ids=decode_old(rows)
    y={};direct={}
    for g in range(8):
        group=rows[17*g:17*g+17]
        ind={};p=ids[group[0]['id']][0]
        for u in group:
            pair,att,mode=ids[u['id']];assert p==pair
            for m in ([mode] if any(att) else [0,1]):ind[m,att]=u['id']
        assert len(ind)==18
        for k in MODELS:
            for w in range(2):
                for c in range(3):
                    for a in range(2):
                        v=[]
                        for h in [0,1]:
                            keys=[ind[w,(sign,c-1) if h==0 else (c-1,sign)] for sign in (-1,1)]
                            v.append([gold[k][z][a] for z in keys])
                        t=('old',k,g,w,c,a);y[t]=p
                        direct[t]=(np.diff(np.array(v),axis=1)[:,0,:]*(1-2*a)).tolist()
    return y,direct
def main():
    verify('分解前.json');verify('分解封存.json')
    assert build()==(HERE/'送出.json').read_bytes()
    items=records();solved=read(HERE/'分解/solved.json')
    prior=read(HERE/'核对.json')
    assert len(items)==len(solved)==1408
    lines=read(HERE.parent/'名次解释'/'inputs.json')
    raw={k:{} for k in MODELS}
    old=HERE.parent/'名次解释'
    for k in MODELS:
        for f in sorted((old/'执行'/k).glob('*.json')):
            for t in read(f)['answers']:
                if t['col']<4:continue
                a,j=divmod(t['col']-4,4)
                raw[k].setdefault(t['row'],[[None]*4 for _ in range(2)])[a][j]=sum(t['logp'][1])-sum(t['logp'][0])
    old_map,old_array=tables(raw)
    _,_,labels,_=data()
    a,b=np.indices((4,4));ok=(a//2!=b//2)
    use=dict(free=np.ones_like(ok),rank=ok,same=ok&((a^b)==2),opposite=ok&((a^b)==3),
             first0=ok&(a<2),first1=ok&(a>=2))
    out={k:{} for k in MODELS};obs={}
    for (key,m),entry in zip(items,solved,strict=True):
        case,k,g,*params=key
        if case=='old':
            j,l=old_map[key];w,c,ask=params
            assert old_array[key]==m
            groups=['old']+(['old_alone'] if c==1 else ['old_two'])
        else:
            [ask]=params
            s,r,i,n,x,y,w=labels[g*4].tolist()
            j,l=2*r+i,2*(1-r)+n
            groups=['new','new_different' if i!=n else 'new_same','near_'+str(x)+str(y)]
        t=np.array(m)
        t/=abs(t).sum()
        f=t[0,:,None]+t[1,None,:]
        assert np.allclose(f.ravel(),entry['vals'],atol=1e-14,rtol=0)
        margins=np.stack([f-f[a^1,b],f-f[a,b^1]],-1)
        assert np.allclose(margins.reshape(16,2),entry['adv'],atol=1e-14,rtol=0)
        picks={}
        for name,v in use.items():
            p=np.where(v,f,-np.inf).argmax();r,c=divmod(int(p),4)
            d=f[r,c]-f[v&((a!=r)|(b!=c))].max()
            choice=4*r+c if d>EPS else -1
            assert choice==entry['pick'][name][0] and abs(d-entry['pick'][name][1])<1.e-14
            picks[name]=choice
        truth=4*j+l
        first,second=[float(x) for x in margins[j,l]]
        opp=f[j,l]-f[np.ix_([j^2,j^3],[l^2,l^3])].max()
        joint=f[j,l]-max(f[j^2,l^2],f[j^3,l^3])
        tests=dict(free=picks['free']==truth,rank=picks['rank']==truth,
                   equal_or_diff=picks['same' if (j^l)==2 else 'opposite']==truth,
                   fixed=picks['first'+str(j//2)]==truth,left=first>EPS,right=second>EPS,
                   other_order=opp>EPS,pooled=first+second>EPS)
        assert tests['rank']==(min(first,second,opp)>EPS)
        assert tests['fixed']==(min(first,second)>EPS)
        assert tests['equal_or_diff']==(min(first+second,joint)>EPS)
        assert not tests['free'] or tests['rank']
        assert not tests['rank'] or tests['equal_or_diff'] and tests['fixed']
        tests.update(help=tests['equal_or_diff'] and not tests['rank'],
                     hidden_industry=tests['equal_or_diff'] and not tests['fixed'],
                     only_order=tests['equal_or_diff'] and tests['fixed'] and not tests['rank'],
                     negative=tests['equal_or_diff'] and min(first,second)<-EPS)
        if case=='new':assert picks['rank']==prior[k]['metrics']['score']['full']['rank']['chosen'][g][ask]
        obs['.'.join(map(str,key))]=dict(gold=truth,adv=[first,second,float(opp),float(joint)],picks=picks)
        for group in groups:
            agg=out[k].setdefault(group,Counter());agg.update({name:int(v) for name,v in tests.items()});agg['n']+=1
    for k in MODELS:
        assert out[k]['new']['rank']==prior[k]['metrics']['score']['full']['rank']['hits']
        assert out[k]['old']['equal_or_diff']==read(old/'合读核对.json')[k]['answer']['L']['count']
        for g,x in out[k].items():
            assert x['help']==x['hidden_industry']+x['only_order']
            if k=='dec' or g in ('new','old'):
                print(k,g,*[x[f] for f in ('n','free','rank','equal_or_diff','fixed','help','hidden_industry','only_order','negative')])
    return dict(counts=out,events=dict(sorted(obs.items())))
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
