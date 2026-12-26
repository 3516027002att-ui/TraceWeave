"""Preflight deliberately incomplete, incorrect and correct structured fields. No model runs."""
from grade import *
def tests():
    keys=read(R/'核验键.json')
    case=next(q for q in keys['b03'] if q.get('focus')=='61%')
    a=article('b03')['full']
    i={'id':case['id'],'answer':'Y','reason':'有该系数',
       'evidence':[['P44','61%'],['T2R4','1=WP | 2=0.612***'],['T2R1','Pooled']]}
    def test(**kw):
        r=evaluate(case,'full',a,[{**i,**kw}],'located')
        return [r['original'],r['locations'],r['fields'],r['recovered'],r['error']]
    correct=[True,True,True,True,'none']
    assert test()==correct
    assert test(answer='N')==[False,True,True,False,'over']
    assert test(evidence=[['P44','61%'],['T2R20','2=0.612'],['T2R1','Pooled']])==[True,False,False,False,'none']
    assert test(evidence=[['P44','61%'],['T2R4','0.473'],['T2R1','Pooled']])==[True,True,False,False,'none']
    assert test(evidence=[['P44','61%']])==[True,False,False,False,'none']
    assert test(reason='我把它读成了 R-square')==correct  # stated limitation
    assert test(evidence=i['evidence']+[['T4','not in table']])[3]==False
    assert evaluate(case,'full',a,[i,i],'located')['choice']=='duplicate'
    f={'p':'P44','focus':'61%','quote':'61%','t':'T2','prior':'Y','delta':'重复','work':'WP','evidence':i['evidence'][1:]}
    free=lambda rows:evaluate(case,'full',a,rows,'free')
    assert free([f])['recovered']
    assert not free([{**f,'t':'T3'}])['recovered']
    assert free([f,{**f,'prior':'N'}])['choice']=='conflict'
    assert free([f,f])['recovered']
    assert free([])['choice']=='omitted'
    assert normalize('2,539,229')=='2539229' and normalize('−0.196')=='-0.196' and normalize('77 percent')=='77'
    for it in [q for qs in keys.values() for q in qs if q['kind']=='H']:
        avail=article(it['code'])
        for m in MODES:assert normalize(it['focus']) in numbers(avail[m][it['p']],it['p']),it['focus']
    for kind in ('H','D','R'):
        for ref in 'YN':
            q=next(x for group in keys.values() for x in group if x['kind']==kind and x['ref']['full']==ref)
            attempt=dict(id=q['id'],answer='N' if ref=='Y' else 'Y')
            res=evaluate(q,'full',{},[attempt],'located')
            assert res['error']=={'H':{'Y':'over','N':'erase'},'D':{'Y':'erase','N':'over'},'R':{'Y':'role','N':'role'}}[kind][ref]
    print('Checks passed. Limitation reproduced: changing only prose while preserving the answer code and quotations is invisible to this scorer.')
if __name__=='__main__':
    assert __debug__
    tests()
