"""Independent projection from local matches to shared objects; no re-ranking or tuning."""
from check_result import *
from itertools import combinations
from statistics import mean
P=list(combinations(range(24),2))
def common(x):
    g=groups(x)
    return {pair:g[i]&g[j]for pair in P for i,j in [pair]if i in g and j in g and g[i]&g[j]}
def supported(gold,sel,f):
    g=common(gold);pred=common(sel)
    both=set(pred)&set(g)
    named={k for k in both if g[k]&pred[k]}
    counts=Counter(i for i,j in sel)
    m=len(f)
    def prob(a,b,h):
        # Exact hypergeometric count in row 1, then miss all those sites in row 2.
        no=sum(math.comb(h,r)*math.comb(m-h,a-r)*math.comb(m-r,b)for r in range(min(a,h)+1))
        return 1-Fraction(no,math.comb(m,a)*math.comb(m,b))
    chance=sum(prob(counts[i],counts[j],len(v)) for (i,j),v in g.items())
    merged=common([(i,f[j])for i,j in sel])
    scores=[len(g),len(pred),len(both),len(named),len(set(merged)-set(g)),float(chance)]
    return scores,dict(unbacked=sorted([list(v)for v in both-named]),extra_by_collapse=len(set(merged)-set(g)-set(pred)),
        evidence=[[i,j,sorted(g[i,j]&pred[i,j])]for i,j in sorted(named)])
def main():
    assert __debug__
    for p in ('共引复算封存','共引复算前','明示计分封存','明示真值','共引执行封存'):verify(p+'.json')
    data=material();truth=read('truth.json');free=read('独立阅读核对.json');res=read('明示计分/result.json')
    co=read('共引复算/co.json');z=np.load('共引执行/joint.npz')
    assert set(co)==set(data)
    details={};out={};counts=Counter()
    for code,e in data.items():
        k=code[1:];f=e['f'];gold=set(map(tuple,truth[k]));g=common(gold)
        selected={key:set(map(tuple,res[code][key]['top'][:12]))for key in PRIMARY}
        if code.startswith('v'):
            for method in ('free','strict'):
                selected[method]={(a['p'],a['f'])for a in free[k]['details']if a['valid']and (method=='free'or (a['quote']and a['caption']))}
        r=co[code]
        assert set(r['projected'])==set(selected)
        u=details[code]=dict(projected={},direct={},truth=[[i,j,sorted(s)]for (i,j),s in sorted(g.items())])
        for key,h in selected.items():
            expected,o=supported(gold,h,f)
            assert np.allclose(expected,r['projected'][key],rtol=0,atol=1e-13),(code,key)
            u['projected'][key]=o;counts['projected']+=1
        assert len(r['direct'])==31
        for method,d in r['direct'].items():
            scores=z[code+'_'+method]
            idx=sorted(range(len(P)),key=lambda n:(-scores[n],P[n]))
            assert d['top']==idx[:12]
            pos=sorted(idx.index(P.index(pair))+1 for pair in g)
            assert d['hits']==[sum(p<=b for p in pos)for b in [3,6,12]]
            assert (d['ap']is None if not pos else abs(d['ap']-sum(i/v for i,v in enumerate(pos,1))/len(pos))<1e-13)
            if method.endswith('_same'):
                arg=z[code+'_'+method[:-4]+'arg']
                items=[]
                for n in idx[:12]:
                    a,b=P[n];s=g.get((a,b),set());pro=np.flatnonzero(arg[n]).tolist()
                    items.append([a,b,sorted(s),pro,sorted(s&set(pro))])
                u['direct'][method]=items
            counts['direct']+=1
    for group,docs in {**GROUPS,'held_no_t2':['t1','i2','i3']}.items():
        for v in 'vd':
            keys=[v+n for n in docs]
            agg=out[v+group]=dict(docs=docs,truth=sum(len(truth[n])for n in docs),real_pairs=sum(len(details[x]['truth'])for x in keys),addresses={},projected={},direct={})
            for method in res[keys[0]]:
                rs=[res[code][method] for code in keys]
                vals=[r['cut']['12']for r in rs]
                agg['addresses'][method]=dict(hits=[sum(r['cut'][str(c)]['hits']for r in rs)for c in (6,12,24)],ap=mean(r['ap']for r in rs),
                     each=[h['hits']for h in vals],complete=sum(x['complete']for x in vals),unmarked=sum(x['no_ref']for x in vals),
                     conditional=[sum(x['conditional'][i]for x in rs)for i in range(2)])
            if v=='v':
                agg['reader']={lab:sum(free[n]['counts'][lab]for n in docs)for lab in ('submitted','gold','strict','validboth','complete','completeStrict')}
            for m in co[keys[0]]['projected']:
                agg['projected'][m]=[sum(co[code]['projected'][m][i]for code in keys)for i in range(6)]
            for m in co[keys[0]]['direct']:
                a=[co[x]['direct'][m]for x in keys]
                ap=[j['ap']for j in a if j['ap']is not None]
                b=dict(hits=[sum(j['hits'][i]for j in a)for i in range(3)],ap=mean(ap)if ap else None,m=len(ap))
                if m.endswith('_same'):
                    items=[q for code in keys for q in details[code]['direct'][m][:6]]
                    b.update(backed=sum(bool(s[-1])for s in items),guaranteed=sum(s[3]==s[4]for s in items))
                agg['direct'][m]=b
    print(counts)
    for name in out:
        val=out[name]
        print(name,val['truth'],val['real_pairs'],*[val['addresses'][m]['hits'][1] for m in (T,E,Q)],val['projected'][Q][:4],val['direct']['qwen12_same']['hits'][1],val['direct']['qwen12_any']['hits'][1])
    writenew('共引证据核对.json',details);writenew('分组统计.json',out)
    z.close()
if __name__=='__main__':main()
