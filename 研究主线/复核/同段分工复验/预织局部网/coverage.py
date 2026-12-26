"""Check joint coverage in the four predeclared projections. Reuse sealed scores."""
from judge import get,put,sha,B,labels,sys
from collections import Counter
def external():
    D=B.parent/'数字回指'
    assert sha(D/'trace.json')=='d3cac125f97ea582cef195fddcbff5c2a62db55bb259c2d1adb66b08f41a67a3'
    assert sha(D/'scope.json')=='bdbb7776ec0ff74d0153a1138a250fe35ba9a87e701ed71bba2fab90abb5931f'
    t=get(D/'trace.json')
    s=get(D/'scope.json')
    g=get(B/'graph.json')
    n=g['nodes']
    assert len(t['items'])==len(s['scopes'])==2
    for case,scope in zip(t['items'],s['scopes'],strict=True):
        k={37:'P',47:'C'}[case['p']]
        link,=case['links']
        assert case['report']==scope['p']==n[k+'s!']['anchors'][0]['container']
        assert case['eq']==n['context']['anchors'][1]['container']
        assert link['total'] in n[k+'s!']['anchors'][0]['quote'] and link['total_span']==scope['found']
        assert n[k+'s']['expression']=='+'.join(case['terms'])
        assert scope['found'][0][1]<=scope['stop'] and scope['site']==link['scope']
        for sym,field,row,col,cell,val in link['values']:
            role='b' if '·' not in field else 'd'
            name='base' if role=='b'else'difference'
            assert case['roles'][name][0][0]==sym==n[k+role]['symbol'] and field==case['field'][sym]
            v=n[k+role+'#']
            assert v['value']==val and v['field']==field
            assert v['anchors'][1]==dict(container=link['table'],row=row,col=col,quote=cell)
        later,=case['later']
        assert later['source'] and later['p']==50 and later['symbol']==n[k+'d']['symbol']
        assert s['downstream'][later['symbol']][0]==n[k+'d#']['value']
        assert later['number_span'][0][2] in n[k+'d*']['anchors'][0]['quote']
    assert [r[:2] for r in g['swaps_P_C_sum_sign_named']if r[-1]]==[[0,0]]
    return t['totals']
def rank(r,sc):
    v=sc[r['order'].index(r['target'])]
    return [1+sum(t>v+1e-8 for t in sc),sum(t>=v-1e-8 for t in sc)]
def safe(r,base,alt):
    # Conservative if a first-place tie in the text. All first-place choices must succeed.
    gold=r['order'].index(r['target'])
    for first,v in enumerate(base):
        if v<max(base)-1e-8 or first==gold:continue
        if any(alt[j]>=alt[gold]-1e-8 for j in range(6)if j not in (first,gold)):return False
    return True
def evaluate(rows,values,text):
    rk={}
    mix={}
    for r,sc,base in zip(rows,values,text,strict=True):
        key=r['label']
        rk.setdefault(key,[]).append(rank(r,sc))
        mix.setdefault(key,[]).append(safe(r,base,sc))
    def cost(keys):
        return [max(pair[col]for lab in keys for pair in rk[lab])for col in [0,1]]
    ans={}
    for group in 'RMF':
        keys=[lab for lab in rk if lab.startswith(group)]
        row=dict(all=cost(keys),kept2=sorted(lab for lab in keys if cost([lab])[1]<=2),
            hybrid=sorted(lab for lab in keys if all(mix[lab])))
        if group!='F':
            for tag in 'PC':
                row[tag]=cost([group+tag+t+'!'for t in 'bds'])
            row['later']=cost([group+tag+'d*'for tag in 'PC'])
        else:row['pairs']=[cost(['F'+tag+t+style for t in 'bs'])for tag in 'PC'for style in '12']
        ans[group]=row
    return dict(groups=ans,ranks=rk,hybrid=mix)
def report():
    rows=labels()
    assert sha(B/'predictions.json')==get(B/'predictions.lock.json')['output']
    raw=get(B/'predictions.json')
    base=raw['text']['word1']
    out={k:{m:evaluate(rows,v,base)for m,v in modes.items()}for k,modes in raw.items()}
    for k,block in out.items():
        for name,z in block.items():
            for key,row in z['groups'].items():
                orig=set(out['text']['word1']['groups'][key]['kept2'])
                if k=='text'and name=='word1':assert orig==set(row['hybrid'])
                row['gain']=sorted(set(row['hybrid'])-orig)
                row['loss']=sorted(orig-set(row['hybrid']))
    return dict(external=external(),out=out)
def show(out):
    for k,methods in out.items():
        print(k)
        for name,v in methods.items():
            z=v['groups']
            if k=='text'or name in ('mean12','mass12','max4')or any(z[grp]['gain']and not z[grp]['loss']for grp in 'RM'):
                print(name,*[(g,z[g]['all'][1],z[g]['later'][1],len(z[g]['kept2']),z[g]['gain'],z[g]['loss'])for g in 'RM'])
        for group in 'RM':
            print(group,'both p50 within2',sum(t['groups'][group]['later'][1]<=2 for t in methods.values()),
                'all min',min(t['groups'][group]['all'][1] for t in methods.values()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    assert sha(B/'coverage.md')=='3124556044c7e7a1a2261ac471562097e6ed7d5db67ed5b7af431f0b713a51d8'
    obj=report()
    obj['pins']={s:sha(B/s)for s in ['coverage.md','coverage.py','judge.lock.json','predictions.lock.json','graph.json']}
    path=B/'coverage.json'
    if sys.argv[1]=='write':put(path,obj)
    assert get(path)==obj
    show(obj['out'])
