"""Development example only. Expand hidden reference assignments, never score a reader against fabricated labels."""
from check_development import original_xml,collect,text,read,HERE,links,make_data,visible,cli
from itertools import product
from copy import deepcopy
def check():
    doc=original_xml("t0")
    idx=read(HERE/'密封/t0.json')
    targets=[idx['ids'][i] for i in (14,1)]
    assert targets==['pone.0322068.g010','pone.0322068.g011']
    initial=make_data('t0',doc,idx['order'])
    assert initial[0]==visible('t0')
    results=[]
    for a,b in product([10,11],repeat=2):
        now=deepcopy(doc)
        nodes=[x for x in now.iter('xref') if x.get('rid') in targets]
        assert len(nodes)==2
        for n,x in zip([a,b],nodes):
            x.text='Fig '+str(n)
            x.set('rid',targets[n-10])
        t=make_data('t0',now,idx['order'])
        assert t==initial
        _,_,obj,q,_=collect(now)
        rel=[(i,idx['ids'].index(rid))for i,rid,ok,x in links(q,obj) if ok and i in (11,12)]
        assert [i for i,h in rel]==[11,12]
        assert all(q[k].find('.//xref').get('rid')==targets[v-10]for k,v in ((11,a),(12,b)))
        assert 'format of the bus shelters' in t[0]['p'][11] and 'without bus shelters' in t[0]['p'][12]
        results.append(dict(original=(a,b)==(10,11),xml=[a,b],pairs=[list(p)for p in rel],same=a==b,distinct=len({a,b}),
            count10=int(a==10)+int(b==10),total=2))
    groups={}
    for name,reveal in [('none',lambda r:0),('first',lambda r:r['xml'][0]),('count',lambda r:r['count10']),('same',lambda r:r['same']),('both',lambda r:(r['count10'],r['xml'][0]))]:
        r0=next(r for r in results if r['original'])
        keep=[r for r in results if reveal(r)==reveal(r0)]
        groups[name]=dict(n=len(keep),same=sorted(set(r['same'] for r in keep)),possible=[r['xml'] for r in keep])
    assert [g['n'] for g in groups.values()]==[4,2,2,2,1]
    return {'versions':results,'given_original_side_information':groups}
if __name__=='__main__':cli(check)
